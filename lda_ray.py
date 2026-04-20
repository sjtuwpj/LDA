"""
Distributed LDA with Ray + SQLite checkpoint.
SMB streaming: reads and writes parquet files directly over SMB (no mount needed).

Input:  smb://ad.umn.edu/umn/CSOM/Research/csom_wan01680_research/cc_track_fulltext/url_snapshots
Output: smb://ad.umn.edu/umn/CSOM/Research/csom_wan01680_research/cc_track_fulltext/LDA_results

Prerequisites (on cluster nodes):
    pip install pysmb pandas numpy ray tomotopy

Usage:
  python lda_ray.py --init
  python lda_ray.py --workers 30
  python lda_ray.py --status
  python lda_ray.py --reset
  python lda_ray.py --rerun
"""

import os
import sys
import time
import sqlite3
import logging
import argparse
import traceback
import tempfile
from io import BytesIO
from pathlib import Path

import ray
import pandas as pd
import numpy as np
import tomotopy as tp

# ─── SMB Config ────────────────────────────────────────────────────────────────
SMB_BASE = "smb://ad.umn.edu/umn/CSOM/Research/csom_wan01680_research/cc_track_fulltext"

LDA_DATA_DIR    = os.environ.get("LDA_DATA_DIR",    f"{SMB_BASE}/url_snapshots")
LDA_RESULTS_DIR = os.environ.get("LDA_RESULTS_DIR", f"{SMB_BASE}/LDA_results")
DB_PATH         = os.path.join(LDA_RESULTS_DIR, "lda_tasks.db")
LOG_DIR         = os.path.join(LDA_RESULTS_DIR, "logs")

NUM_TOPICS = int(os.environ.get("LDA_TOPICS", "10"))
LDA_ITER   = int(os.environ.get("LDA_ITER",   "5"))
RAY_ADDRESS = os.environ.get("RAY_ADDRESS",  None)


# ─── SMB URL helpers ────────────────────────────────────────────────────────────
def _smb_url_parse(smb_url):
    """
    Parse smb://server/share/path into (server, share, path).
    """
    if not smb_url.startswith("smb://"):
        return None, None, smb_url
    parts = smb_url[len("smb://"):].split("/", 2)
    if len(parts) < 3:
        return parts[0], parts[1], ""
    return parts[0], parts[1], parts[2]


def _smb_join(base_url, *parts):
    """
    Join SMB URL with path components using forward slashes.
    Cross-platform safe (avoids os.path.join using backslash on Windows).
    """
    parts = [p.strip("/") for p in parts if p]
    if not parts:
        return base_url
    return base_url.rstrip("/") + "/" + "/".join(parts)


# ─── SMB I/O (pysmb) ────────────────────────────────────────────────────────────
def _smb_get_conn(smb_url):
    """
    Create and connect a pysmb SMBConnection for the given smb:// URL.
    Prefers Kerberos (kinit), falls back to SMB_USER/SMB_PASS env vars.
    """
    import socket
    from smb import SMBConnection

    server, share, _ = _smb_url_parse(smb_url)
    if not server:
        raise ValueError(f"Not an SMB URL: {smb_url}")

    user = os.environ.get("SMB_USER", "guest")
    password = os.environ.get("SMB_PASS", "")
    domain = os.environ.get("SMB_DOMAIN", "")
    ip = socket.gethostbyname(server)

    # Kerberos: no user/pass means try default kinit ticket
    use_kerberos = bool(os.environ.get("KRB5CCNAME")) or (not user or user == "guest")

    conn = SMBConnection(
        user if not use_kerberos else "",
        password if not use_kerberos else "",
        socket.gethostname(),
        server,
        domain=domain,
        use_kerberos=use_kerberos,
    )
    conn.connect(ip, 445)
    return conn, server, share


def _read_parquet_via_smb(smb_url):
    """Read a parquet file over SMB, return DataFrame. No local mount needed."""
    conn, server, share = _smb_get_conn(smb_url)
    _, _, path = _smb_url_parse(smb_url)
    try:
        data = BytesIO()
        conn.retrieveFile(share, path, data)
        data.seek(0)
        return pd.read_parquet(data)
    finally:
        conn.close()


def _write_parquet_via_smb(df, smb_url):
    """Write a DataFrame to a parquet file over SMB via pysmb."""
    conn, server, share = _smb_get_conn(smb_url)
    _, _, path = _smb_url_parse(smb_url)

    tmp = tempfile.NamedTemporaryFile(suffix=".parquet", delete=False)
    tmp_path = tmp.name
    tmp.close()

    try:
        df.to_parquet(tmp_path)
        with open(tmp_path, "rb") as f:
            data = f.read()

        def send_chunk(stmt, callback, chunk=data):
            stmt.write(chunk)
            callback(None)

        conn.storeFile(share, path, send_chunk)
    finally:
        os.unlink(tmp_path)
        conn.close()


def _smb_rglob(smb_base_url, pattern="*.parquet"):
    """
    Recursively glob files under an SMB URL.
    Yields full smb:// URLs for matching files.
    """
    import fnmatch
    import socket
    from smb import SMBConnection

    server, share, base_path = _smb_url_parse(smb_base_url)
    if not server:
        return

    user = os.environ.get("SMB_USER", "guest")
    password = os.environ.get("SMB_PASS", "")
    domain = os.environ.get("SMB_DOMAIN", "")
    ip = socket.gethostbyname(server)
    use_kerberos = bool(os.environ.get("KRB5CCNAME")) or (not user or user == "guest")

    conn = SMBConnection(
        user if not use_kerberos else "",
        password if not use_kerberos else "",
        socket.gethostname(),
        server,
        domain=domain,
        use_kerberos=use_kerberos,
    )
    conn.connect(ip, 445)

    def _walk(dir_path):
        try:
            entries = conn.listPath(share, dir_path)
        except Exception:
            return
        dirs = []
        for entry in entries:
            if entry.isDirectory:
                if entry.filename not in (".", ".."):
                    dirs.append(entry.filename)
            else:
                if fnmatch.fnmatch(entry.filename, pattern):
                    full_path = (dir_path + "/" + entry.filename).lstrip("/")
                    yield f"smb://{server}/{share}/{full_path}"
        for d in dirs:
            subdir = (dir_path + "/" + d).lstrip("/")
            yield from _walk(subdir)

    yield from _walk(base_path)
    conn.close()


# ─── Stopwords ─────────────────────────────────────────────────────────────────
STOPWORDS = frozenset({
    'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her',
    'was', 'one', 'our', 'out', 'get', 'has', 'him', 'his', 'how', 'its',
    'may', 'new', 'now', 'old', 'see', 'way', 'who', 'did', 'she', 'use',
    'too', 'any', 'from', 'this', 'that', 'with', 'have', 'they', 'what', 'when',
    'where', 'which', 'their', 'there', 'been', 'more', 'will', 'other', 'about',
    'just', 'some', 'them', 'than', 'then', 'into', 'only', 'also', 'back', 'after',
    'over', 'such', 'most', 'because', 'through', 'before', 'your', 'very',
    'time', 'year', 'years', 'first', 'last', 'long', 'great', 'little', 'own',
    'well', 'find', 'here', 'many', 'said', 'each', 'made', 'move', 'must', 'make',
    'much', 'take', 'three', 'even', 'look', 'down', 'being', 'both',
    'could', 'between', 'same', 'never', 'under', 'around', 'should', 'above',
    'without', 'while', 'though', 'something', 'everything', 'nothing',
    'going', 'keep', 'put', 'still', 'every', 'want', 'given', 'coming', 'might',
    'became', 'becomes', 'along', 'another', 'among', 'however', 'throughout',
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
    'january', 'february', 'march', 'april', 'june', 'july', 'august',
    'september', 'october', 'november', 'december',
})

# ─── Logging ─────────────────────────────────────────────────────────────────
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "driver.log")),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("driver")


# ─── Database ─────────────────────────────────────────────────────────────────
def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=120)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path       TEXT    UNIQUE NOT NULL,
            status          TEXT    NOT NULL DEFAULT 'pending',
            assigned_actor  TEXT,
            started_at      REAL,
            completed_at    REAL,
            error           TEXT,
            n_docs          INTEGER,
            topic_counts    TEXT,
            created_at      REAL    DEFAULT (unixepoch('now'))
        )
    """)
    c.execute("CREATE INDEX IF NOT EXISTS idx_status ON tasks(status)")
    conn.commit()
    conn.close()


def discover_tasks():
    """
    Recursively find all .parquet files under LDA_DATA_DIR.
    Handles both local/NFS paths (Path.rglob) and SMB URLs (smbclient walk).
    """
    conn = sqlite3.connect(DB_PATH, timeout=120)
    c = conn.cursor()

    c.execute("""
        UPDATE tasks
        SET status='pending', assigned_actor=NULL, started_at=NULL
        WHERE status='in_progress'
    """)
    if c.rowcount > 0:
        logger.warning(f"Reset {c.rowcount} stale in_progress tasks")

    if LDA_DATA_DIR.startswith("smb://"):
        files = list(_smb_rglob(LDA_DATA_DIR, "*.parquet"))
        logger.info(f"Scanning SMB {LDA_DATA_DIR}: found {len(files)} parquet files")
    else:
        files = sorted([str(f) for f in Path(LDA_DATA_DIR).rglob("*.parquet")])
        logger.info(f"Scanning local {LDA_DATA_DIR}: found {len(files)} parquet files")

    inserted = 0
    for fp in files:
        c.execute("SELECT id FROM tasks WHERE file_path = ?", (fp,))
        if c.fetchone() is None:
            c.execute(
                "INSERT INTO tasks(file_path, status) VALUES (?, 'pending')",
                (fp,),
            )
            inserted += 1

    conn.commit()
    conn.close()
    logger.info(f"Discovered {len(files)} parquet files ({inserted} new tasks)")


def claim_task(actor_name):
    """Atomically claim a pending task. Uses BEGIN IMMEDIATE for NFS/SMB safety."""
    conn = sqlite3.connect(DB_PATH, timeout=120)
    try:
        conn.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError:
        conn.close()
        return None

    c = conn.cursor()
    now = time.time()

    c.execute("""
        UPDATE tasks
        SET status='in_progress', assigned_actor=?, started_at=?
        WHERE id = (
            SELECT id FROM tasks
            WHERE status='pending'
            ORDER BY id
            LIMIT 1
        )
    """, (actor_name, now))

    if c.rowcount == 0:
        conn.rollback()
        conn.close()
        return None

    c.execute(
        "SELECT id, file_path FROM tasks WHERE assigned_actor=? AND status='in_progress' ORDER BY id LIMIT 1",
        (actor_name,),
    )
    row = c.fetchone()
    conn.commit()
    conn.close()
    return (row[0], row[1]) if row else None


def complete_task(task_id, error, n_docs, topic_counts):
    conn = sqlite3.connect(DB_PATH, timeout=60)
    c = conn.cursor()
    now = time.time()
    if error:
        c.execute(
            "UPDATE tasks SET status='failed', error=?, completed_at=? WHERE id=?",
            (error, now, task_id),
        )
    else:
        c.execute(
            "UPDATE tasks SET status='completed', completed_at=?, n_docs=?, topic_counts=? WHERE id=?",
            (now, n_docs, str(topic_counts), task_id),
        )
    conn.commit()
    conn.close()


def get_stats():
    conn = sqlite3.connect(DB_PATH, timeout=60)
    c = conn.cursor()
    c.execute("SELECT status, COUNT(*) FROM tasks GROUP BY status")
    rows = dict(c.fetchall())
    conn.close()
    return {
        "pending":     rows.get("pending", 0),
        "in_progress": rows.get("in_progress", 0),
        "completed":   rows.get("completed", 0),
        "failed":      rows.get("failed", 0),
    }


# ─── LDA per file ──────────────────────────────────────────────────────────────
def process_one_file(file_path):
    t0 = time.time()
    logger.info(f"Processing: {file_path}")

    # Read parquet — works for both local paths and SMB URLs
    df = _read_parquet_via_smb(file_path)
    texts = df["full_text"].astype(str).str.lower().tolist()

    tokenized = []
    for t in texts:
        tokens = [w for w in t.split() if len(w) >= 3 and w not in STOPWORDS]
        if len(tokens) >= 2:
            tokenized.append(tokens)

    if not tokenized:
        return {"error": "No valid documents", "file_path": file_path,
                "n_docs": 0, "topic_counts": {}, "doc_topics": []}

    model = tp.LDAModel(
        tw=tp.TermWeight.ONE, min_cf=10, rm_top=10,
        k=NUM_TOPICS, alpha=0.1, eta=0.01, seed=42,
    )
    for tokens in tokenized:
        model.add_doc(tokens)
    model.train(0)
    model.train(LDA_ITER, workers=1)

    doc_topics = []
    for doc in model.docs:
        td = doc.get_topic_dist()
        doc_topics.append(
            int(np.argmax(td)) if (td is not None and len(td) > 0) else -1
        )

    topic_counts = {i: doc_topics.count(i) for i in range(NUM_TOPICS)}
    logger.info(f"  {Path(file_path).name}: {len(tokenized)} docs, {time.time()-t0:.1f}s")

    return {
        "error": None, "file_path": file_path,
        "n_docs": len(tokenized), "topic_counts": topic_counts,
        "doc_topics": doc_topics,
    }


# ─── Ray Worker Actor ─────────────────────────────────────────────────────────
@ray.remote
class Worker:
    """
    Ray actor. Each actor repeatedly claims and processes tasks.
    Ray distributes actors across cluster nodes automatically.
    """

    def __init__(self, actor_name):
        self.actor_name = actor_name
        self.tasks_done = 0
        safe_name = actor_name.replace(":", "_").replace("/", "_")
        self.log_file = os.path.join(LOG_DIR, f"actor_{safe_name}.log")
        os.makedirs(LOG_DIR, exist_ok=True)
        handler = logging.FileHandler(self.log_file, mode='w')
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logging.getLogger().addHandler(handler)
        self.log(f"Initialized (pid={os.getpid()})")

    def log(self, msg):
        logging.getLogger().info(f"[{self.actor_name}] {msg}")

    def process_one(self):
        """Claim one task and process it. Returns True if claimed, False if none left."""
        task = claim_task(self.actor_name)
        if task is None:
            return False

        task_id, file_path = task
        self.log(f"Claimed task {task_id}: {file_path}")

        try:
            result = process_one_file(file_path)
            if result["error"]:
                complete_task(task_id, result["error"], 0, {})
                self.log(f"Failed: {result['error']}")
            else:
                # Build output path using _smb_join to handle smb:// URLs
                stem = Path(file_path).stem
                out_file = _smb_join(LDA_RESULTS_DIR, f"topics_{stem}.parquet")
                _write_parquet_via_smb(
                    pd.DataFrame({
                        "doc_idx":   range(len(result["doc_topics"])),
                        "top_topic": result["doc_topics"],
                    }),
                    out_file,
                )
                complete_task(task_id, None, result["n_docs"], result["topic_counts"])
                self.log(f"Completed: {result['n_docs']} docs")
            self.tasks_done += 1
        except Exception as e:
            tb = traceback.format_exc()
            logger.error(f"[{self.actor_name}] {file_path}: {e}\n{tb}")
            complete_task(task_id, str(e), 0, {})
            self.tasks_done += 1

        return True

    def run(self):
        """Run until no more pending tasks."""
        while self.process_one():
            pass
        self.log(f"Done. Total: {self.tasks_done} tasks")
        return self.tasks_done


# ─── Launcher ────────────────────────────────────────────────────────────────
def run_workers(n_workers):
    logger.info(f"Spawning {n_workers} Worker actors...")
    t0 = time.time()

    actors = [
        Worker.options(name=f"lda_worker_{i}").remote(f"lda_worker_{i}")
        for i in range(n_workers)
    ]

    results = [actor.run.remote() for actor in actors]
    done = ray.get(results)

    total = time.time() - t0
    total_tasks = sum(done)
    stats = get_stats()

    logger.info(
        f"All done in {total:.1f}s. "
        f"completed={stats['completed']}, failed={stats['failed']}, "
        f"pending={stats['pending']}. Total processed={total_tasks}"
    )
    return total, stats, total_tasks


# ─── CLI ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Distributed LDA — Ray + SQLite + SMB streaming")
    parser.add_argument("--workers",    type=int, default=30)
    parser.add_argument("--init",       action="store_true")
    parser.add_argument("--status",     action="store_true")
    parser.add_argument("--reset",      action="store_true")
    parser.add_argument("--rerun",     action="store_true")
    parser.add_argument(
        "--address", type=str, default=None,
        help="Ray address. 'auto' = cluster. None = local.",
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help=f"Input path. Default: {LDA_DATA_DIR}",
    )
    parser.add_argument(
        "--results-dir", type=str, default=None,
        help=f"Output path. Default: {LDA_RESULTS_DIR}",
    )
    args = parser.parse_args()

    global LDA_DATA_DIR, LDA_RESULTS_DIR, DB_PATH, LOG_DIR
    if args.data_dir:
        LDA_DATA_DIR = args.data_dir
    if args.results_dir:
        LDA_RESULTS_DIR = args.results_dir
    DB_PATH = os.path.join(LDA_RESULTS_DIR, "lda_tasks.db")
    LOG_DIR = os.path.join(LDA_RESULTS_DIR, "logs")

    os.makedirs(LDA_RESULTS_DIR, exist_ok=True)
    init_db()

    ray_kwargs = {"logging_level": "INFO", "ignore_reinit_error": True}
    if args.address:
        ray_kwargs["address"] = args.address
    elif args.workers > 1:
        ray_kwargs["num_cpus"] = args.workers
    ray.init(**ray_kwargs)

    logger.info(f"Ray initialized. Resources: {ray.available_resources()}")

    if args.init:
        discover_tasks()
        stats = get_stats()
        logger.info(
            f"DATA_DIR={LDA_DATA_DIR}\nRESULTS_DIR={LDA_RESULTS_DIR}\n"
            f"DB ready. pending={stats['pending']}, completed={stats['completed']}, "
            f"failed={stats['failed']}"
        )
        ray.shutdown()
        return

    if args.status:
        stats = get_stats()
        print(f"Tasks: {stats['pending']} pending | {stats['in_progress']} "
              f"in_progress | {stats['completed']} completed | {stats['failed']} failed")
        conn = sqlite3.connect(DB_PATH, timeout=60)
        c = conn.cursor()
        c.execute(
            "SELECT file_path, status, assigned_actor FROM tasks "
            "WHERE status!='completed' ORDER BY id"
        )
        for row in c.fetchall():
            print(f"  [{row[1]}] actor={row[2]} | {row[0]}")
        conn.close()
        ray.shutdown()
        return

    conn = sqlite3.connect(DB_PATH, timeout=60)
    c = conn.cursor()
    if args.reset:
        c.execute(
            "UPDATE tasks SET status='pending', assigned_actor=NULL, started_at=NULL, error=NULL "
            "WHERE status='in_progress'"
        )
        print(f"Reset {c.rowcount} in_progress → pending")
    if args.rerun:
        c.execute(
            "UPDATE tasks SET status='pending', assigned_actor=NULL, started_at=NULL, error=NULL "
            "WHERE status IN ('completed', 'failed')"
        )
        print(f"Reset {c.rowcount} completed/failed → pending")
    conn.commit()
    conn.close()

    discover_tasks()
    stats = get_stats()
    logger.info(
        f"Workers={args.workers} | DATA_DIR={LDA_DATA_DIR} | "
        f"pending={stats['pending']}, completed={stats['completed']}, failed={stats['failed']}"
    )
    if stats["pending"] == 0:
        logger.info("No pending tasks.")
        ray.shutdown()
        return

    total, final_stats, total_tasks = run_workers(args.workers)
    logger.info(
        f"Done in {total:.1f}s | completed={final_stats['completed']}, "
        f"failed={final_stats['failed']}, pending={final_stats['pending']}"
    )
    ray.shutdown()


if __name__ == "__main__":
    main()
