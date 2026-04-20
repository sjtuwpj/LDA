"""
Multi-process LDA with database checkpoint.
Each worker claims a task (file) atomically in DB before processing.
Resume-safe: crashed workers leave tasks as 'in_progress' for recovery.

Database: SQLite (shared filesystem via NFS, works on cluster).
Schema:
  tasks(id, file_path, status, assigned_pid, started_at, completed_at, error, n_docs, topic_counts)

Usage:
  # Init / discover tasks (run once on head node)
  python lda_distributed.py --init

  # Run workers (submit as cluster job with --workers N)
  python lda_distributed.py --workers 8

  # Check status
  python lda_distributed.py --status

  # Reset failed/in_progress tasks and rerun
  python lda_distributed.py --reset --rerun

  # Rerun all completed tasks (e.g. after changing params)
  python lda_distributed.py --rerun
"""

import os, sys, time, sqlite3, logging, signal, traceback, argparse
from multiprocessing import Process
from pathlib import Path

import pandas as pd
import numpy as np
import tomotopy as tp

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_DIR   = "T:/cc_data/url_snapshots"
OUTPUT_DIR = "T:/cc_data/LDA_analysis/intermediate"
DB_PATH    = os.path.join(OUTPUT_DIR, "lda_tasks.db")
LOG_DIR    = os.path.join(OUTPUT_DIR, "logs")

NUM_TOPICS = 10
LDA_ITER   = 5
WORKERS    = 8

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

# ─── Logging ───────────────────────────────────────────────────────────────────
def setup_logging(worker_id):
    os.makedirs(LOG_DIR, exist_ok=True)
    log_file = os.path.join(LOG_DIR, f"worker_{worker_id}.log")
    open(log_file, 'w').close()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger()

# ─── Database ─────────────────────────────────────────────────────────────────
def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path       TEXT    UNIQUE NOT NULL,
            status          TEXT    NOT NULL DEFAULT 'pending',
            assigned_pid    INTEGER,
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
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE tasks SET status='pending', assigned_pid=NULL, started_at=NULL "
              "WHERE status='in_progress'")
    if c.rowcount > 0:
        print(f"Reset {c.rowcount} stale in_progress tasks")
    files = sorted(Path(DATA_DIR).rglob("*.parquet"))
    inserted = 0
    for f in files:
        fp = str(f)
        c.execute("SELECT id FROM tasks WHERE file_path = ?", (fp,))
        if c.fetchone() is None:
            c.execute("INSERT INTO tasks(file_path, status) VALUES (?, 'pending')", (fp,))
            inserted += 1
    conn.commit()
    conn.close()
    print(f"Discovered {len(files)} files ({inserted} new)")

def claim_task(worker_id):
    """
    Atomically claim one pending task. Uses BEGIN IMMEDIATE to acquire
    a write lock before SELECT, preventing race conditions between workers.
    Returns (task_id, file_path) or None.
    """
    conn = sqlite3.connect(DB_PATH, timeout=60)
    try:
        conn.execute("BEGIN IMMEDIATE")   # exclusive write lock
    except sqlite3.OperationalError:
        conn.close()
        return None                       # lock busy, another worker got it

    c = conn.cursor()
    now = time.time()

    c.execute("""
        UPDATE tasks
        SET status='in_progress', assigned_pid=?, started_at=?
        WHERE id = (
            SELECT id FROM tasks
            WHERE status='pending'
            ORDER BY id
            LIMIT 1
        )
    """, (worker_id, now))

    if c.rowcount == 0:
        conn.rollback()
        conn.close()
        return None

    c.execute(
        "SELECT id, file_path FROM tasks WHERE assigned_pid=? AND status='in_progress' ORDER BY id LIMIT 1",
        (worker_id,),
    )
    row = c.fetchone()
    conn.commit()
    conn.close()
    return (row[0], row[1]) if row else None

def complete_task(task_id, error, n_docs, topic_counts):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    now = time.time()
    if error:
        c.execute("UPDATE tasks SET status='failed', error=?, completed_at=? WHERE id=?",
                  (error, now, task_id))
    else:
        c.execute("UPDATE tasks SET status='completed', completed_at=?, n_docs=?, topic_counts=? WHERE id=?",
                  (now, n_docs, str(topic_counts), task_id))
    conn.commit()
    conn.close()

def get_task_stats():
    conn = sqlite3.connect(DB_PATH)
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

# ─── Per-file LDA processing ───────────────────────────────────────────────────
def process_file(file_path, worker_id):
    logger = logging.getLogger()
    logger.info(f"Processing: {file_path}")
    t0 = time.time()

    df = pd.read_parquet(file_path)
    texts = df["full_text"].astype(str).str.lower().tolist()

    tokenized = []
    for t in texts:
        tokens = [w for w in t.split() if len(w) >= 3 and w not in STOPWORDS]
        if len(tokens) >= 2:
            tokenized.append(tokens)

    if not tokenized:
        return {"error": "No valid documents", "n_docs": 0, "topic_counts": {}, "doc_topics": []}

    model = tp.LDAModel(
        tw=tp.TermWeight.ONE, min_cf=10, rm_top=10,
        k=NUM_TOPICS, alpha=0.1, eta=0.01, seed=42 + worker_id,
    )
    for tokens in tokenized:
        model.add_doc(tokens)
    model.train(0)
    model.train(LDA_ITER, workers=1)

    doc_topics = []
    for doc in model.docs:
        td = doc.get_topic_dist()
        doc_topics.append(int(np.argmax(td)) if (td is not None and len(td) > 0) else -1)

    topic_counts = {i: doc_topics.count(i) for i in range(NUM_TOPICS)}
    logger.info(f"  Done: {len(tokenized)} docs, {time.time()-t0:.1f}s")

    return {"error": None, "n_docs": len(tokenized),
            "topic_counts": topic_counts, "doc_topics": doc_topics}

# ─── Worker process ────────────────────────────────────────────────────────────
def worker_loop(worker_id):
    logger = setup_logging(worker_id)
    logger.info(f"Worker {worker_id} started (pid={os.getpid()})")

    shutdown = False
    def on_signal(sig, frame):
        nonlocal shutdown
        logger.warning(f"Worker {worker_id} received signal {sig}, exiting after current task")
        shutdown = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT,  on_signal)

    tasks_done = 0
    while not shutdown:
        task = claim_task(worker_id)
        if task is None:
            logger.info(f"Worker {worker_id}: no more tasks, exiting")
            break

        task_id, file_path = task
        logger.info(f"Worker {worker_id} claimed task {task_id}: {file_path}")

        try:
            result = process_file(file_path, worker_id)
            if result["error"]:
                complete_task(task_id, result["error"], 0, {})
            else:
                out_file = os.path.join(OUTPUT_DIR, f"topics_{Path(file_path).stem}.parquet")
                pd.DataFrame({
                    "doc_idx":   range(len(result["doc_topics"])),
                    "top_topic": result["doc_topics"],
                }).to_parquet(out_file)
                complete_task(task_id, None, result["n_docs"], result["topic_counts"])
            tasks_done += 1
        except Exception as e:
            logger.error(f"Worker {worker_id} failed: {file_path}: {e}\n{traceback.format_exc()}")
            complete_task(task_id, str(e), 0, {})

    logger.info(f"Worker {worker_id} done, processed {tasks_done} tasks")

# ─── Cluster launcher ──────────────────────────────────────────────────────────
def launch_cluster(n_workers):
    processes = []
    for i in range(n_workers):
        p = Process(target=worker_loop, args=(i + 1,))
        p.start()
        processes.append(p)
        time.sleep(0.3)
    for p in processes:
        p.join()

# ─── CLI ──────────────────────────────────────────────────────────────────────
def run_main():
    parser = argparse.ArgumentParser(description="Distributed LDA with DB checkpoint")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--init",    action="store_true")
    parser.add_argument("--status",  action="store_true")
    parser.add_argument("--reset",   action="store_true")
    parser.add_argument("--rerun",   action="store_true")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    init_db()

    if args.init:
        discover_tasks()
        stats = get_task_stats()
        print(f"DB ready. pending={stats['pending']}, completed={stats['completed']}, failed={stats['failed']}")
        return

    if args.status:
        stats = get_task_stats()
        print(f"Tasks: {stats['pending']} pending | {stats['in_progress']} in_progress | "
              f"{stats['completed']} completed | {stats['failed']} failed")
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT file_path, status, assigned_pid FROM tasks WHERE status!='completed' ORDER BY id")
        for row in c.fetchall():
            print(f"  [{row[1]}] pid={row[2]} | {row[0]}")
        conn.close()
        return

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    if args.reset:
        c.execute("UPDATE tasks SET status='pending', assigned_pid=NULL, started_at=NULL, error=NULL "
                  "WHERE status='in_progress'")
        print(f"Reset {c.rowcount} in_progress → pending")
    if args.rerun:
        c.execute("UPDATE tasks SET status='pending', assigned_pid=NULL, started_at=NULL, error=NULL "
                  "WHERE status IN ('completed', 'failed')")
        print(f"Reset {c.rowcount} completed/failed → pending")
    conn.commit()
    conn.close()

    discover_tasks()
    stats = get_task_stats()
    print(f"Starting {args.workers} workers. pending={stats['pending']}, "
          f"completed={stats['completed']}, failed={stats['failed']}")
    if stats['pending'] == 0:
        print("No pending tasks.")
        return

    t0 = time.time()
    launch_cluster(args.workers)
    total = time.time() - t0
    stats = get_task_stats()
    print(f"\nDone in {total:.1f}s. completed={stats['completed']}, "
          f"failed={stats['failed']}, pending={stats['pending']}")

if __name__ == "__main__":
    run_main()
