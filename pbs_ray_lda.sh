#!/bin/bash
# ============================================================
#  Distributed LDA via Ray  —  PBS Cluster Job Script
#
#  Cluster: 2 nodes × 30 cores = 60 cores (use 30 workers)
#
#  Paths are SMB URLs (not Linux mount paths):
#    Input:  smb://ad.umn.edu/umn/CSOM/Research/.../url_snapshots
#    Output: smb://ad.umn.edu/umn/CSOM/Research/.../LDA_results
#
#  Performance estimate (based on test data, 30 workers):
#    ~2s per parquet file × 30 workers = ~60 files/min aggregate
#    Expected production: ~2000 docs/file → ~2-3s each → ~45-60 files/min
#    For 10,000 files:   ~2.5-3 hours walltime
#    For 50,000 files:   ~13-16 hours walltime (increase walltime accordingly)
#
#  Memory: ~1 GB per worker peak → 30 GB max on head node
#          Add --mem=60g to PBS -l if your cluster supports it
# ============================================================
#
#PBS -N LDA_RAY
#PBS -l nodes=2:ppn=30
#PBS -l walltime=48:00:00
#PBS -j oe
#PBS -o lda_ray.out
#PBS -M wan01680@umn.edu
#PBS -m abe

set -euo pipefail

rclone copy umn:/csom_wan01680_research/cc_track_fulltext/url_snapshots/snapshot=2017-22 /scratch.network/wan01680


# ── SMB Paths (the real production paths — not Linux mount points) ─────────────
SMB_BASE="/scratch.network/wan01680"
LDA_DATA_DIR="${SMB_BASE}/url_snapshots"
LDA_RESULTS_DIR="${SMB_BASE}/LDA_results"

# ── Worker config ──────────────────────────────────────────────────────────────
N_WORKERS=30          # 1 worker per core
RAY_PORT=6379

# LDA params (override with qsub -v, e.g. -v LDA_TOPICS=20,LDA_ITER=10)
LDA_TOPICS="${LDA_TOPICS:-10}"
LDA_ITER="${LDA_ITER:-5}"

# ── Setup ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HEAD_NODE="$(hostname -f 2>/dev/null || hostname)"
RAY_HEAD_ADDRESS="ray://${HEAD_NODE}:${RAY_PORT}"

export LDA_DATA_DIR LDA_RESULTS_DIR LDA_TOPICS LDA_ITER

# ── PBS environment check ─────────────────────────────────────────────────────
NODES_FILE="${PBS_NODEFILE:-/dev/null}"
if [[ ! -f "$NODES_FILE" ]]; then
    echo "ERROR: Not running under PBS (PBS_NODEFILE not set)"
    exit 1
fi

ALL_NODES=($(awk '!seen[$0]++' "$NODES_FILE"))
N_NODES=${#ALL_NODES[@]}

echo "=========================================="
echo "  PBS Job: LDA Ray Distributed"
echo "=========================================="
echo "  Job ID:       $PBS_JOBID"
echo "  User:         $PBS_O_LOGNAME"
echo "  Email:        $PBS_O_MAIL"
echo "  Walltime:     04:00:00"
echo "  Nodes:        $N_NODES"
echo "  Cores/node:   30"
echo "  Total cores:  $((N_NODES * 30))"
echo "  Workers:      $N_WORKERS"
echo "  LDA_TOPICS:  $LDA_TOPICS"
echo "  LDA_ITER:    $LDA_ITER"
echo "  Head node:   $HEAD_NODE"
echo "  DATA_DIR:    $LDA_DATA_DIR"
echo "  RESULTS_DIR: $LDA_RESULTS_DIR"
echo "  Nodefile:"
cat "$NODES_FILE"
echo "=========================================="

# ── Create output directories ──────────────────────────────────────────────────
mkdir -p "$LDA_RESULTS_DIR"
mkdir -p "$LDA_RESULTS_DIR/logs"

# ── Python env ─────────────────────────────────────────────────────────────────
if ! command -v python &> /dev/null; then
    echo "ERROR: python not found. Loading module..."
    module load python || {
        echo "ERROR: python module not available"
        exit 1
    }
fi

echo "Python: $(python --version)"
echo "Installing packages..."

pip install --quiet pysmb pandas numpy ray tomotopy

python -c "
import ray, tomotopy, pandas, numpy
from smb import SMBConnection
print('Packages OK: ray', ray.__version__,
      '| tomotopy', tomotopy.__version__,
      '| pandas', pandas.__version__)
" || {
    echo "ERROR: Missing packages. Install:"
    echo "  pip install pysmb ray tomotopy pandas numpy"
    exit 1
}

# ── Start Ray head ─────────────────────────────────────────────────────────────
echo "[$(date)] Starting Ray head on $HEAD_NODE ..."

RAY_HEAD_LOG="$LDA_RESULTS_DIR/logs/ray_head.log"

ray start --head \
    --port "$RAY_PORT" \
    --num-cpus "$N_WORKERS" \
    --block \
    &>> "$RAY_HEAD_LOG" &

RAY_HEAD_PID=$!
echo "Ray head pid=$RAY_HEAD_PID, log=$RAY_HEAD_LOG"
sleep 10

# ── Verify head is up ──────────────────────────────────────────────────────────
echo "[$(date)] Verifying Ray head at $RAY_HEAD_ADDRESS ..."
python -c "
import ray
ray.init('$RAY_HEAD_ADDRESS', ignore_reinit_error=True, logging_level='warning')
print('Ray head OK')
print('Resources:', ray.available_resources())
" || {
    echo "ERROR: Cannot connect to Ray head at $RAY_HEAD_ADDRESS"
    echo "Log contents:"
    cat "$RAY_HEAD_LOG"
    exit 1
}
echo "[$(date)] Ray head verified."

# ── Start Ray workers on all nodes ─────────────────────────────────────────────
echo "[$(date)] Starting Ray workers on $N_NODES nodes ..."

for NODE in "${ALL_NODES[@]}"; do
    if [[ "$NODE" == "$HEAD_NODE" ]]; then
        continue
    fi
    echo "  Starting workers on $NODE ..."
    ssh -o StrictHostKeyChecking=no \
        -o BatchMode=yes \
        -o ConnectTimeout=30 \
        "$NODE" \
        "cd $SCRIPT_DIR && \
         mkdir -p $LDA_RESULTS_DIR/logs && \
         ray start --address='$RAY_HEAD_ADDRESS' --num-cpus=30 \
         &>> $LDA_RESULTS_DIR/logs/ray_worker_${NODE}.log &" \
        || echo "  WARNING: ssh to $NODE failed, workers may not start"
done

sleep 15

echo "[$(date)] Workers started. Current resources:"
python -c "
import ray
ray.init('$RAY_HEAD_ADDRESS', ignore_reinit_error=True, logging_level='warning')
res = ray.available_resources()
print('  CPU:', res.get('CPU', 0))
print('  memory:', round(res.get('memory', 0) / 1e9, 1), 'GB')
"

# ── Init DB and discover tasks ─────────────────────────────────────────────────
echo "[$(date)] Initializing task DB..."
python lda_ray.py \
    --init \
    --address "$RAY_HEAD_ADDRESS" \
    &>> "$LDA_RESULTS_DIR/logs/driver.log"

STATS=$(python -c "
import sqlite3
db = '$LDA_RESULTS_DIR/lda_tasks.db'
conn = sqlite3.connect(db, timeout=30)
c = conn.cursor()
c.execute('SELECT status, COUNT(*) FROM tasks GROUP BY status')
print(dict(c.fetchall()))
conn.close()
" 2>/dev/null || echo "{}")

echo "[$(date)] Task stats: $STATS"

N_PENDING=$(echo "$STATS" | python -c "import sys,json; d=eval(sys.stdin.read()); print(d.get('pending',0))" 2>/dev/null || echo "0")
if [[ "$N_PENDING" == "0" ]]; then
    echo "WARNING: No pending tasks found. Check DATA_DIR: $LDA_DATA_DIR"
fi

# ── Run LDA ─────────────────────────────────────────────────────────────────────
echo "[$(date)] Launching $N_WORKERS workers..."
echo "  Log: $LDA_RESULTS_DIR/logs/driver.log"

START_TIME=$(date +%s)
python lda_ray.py \
    --workers "$N_WORKERS" \
    --address "$RAY_HEAD_ADDRESS" \
    &>> "$LDA_RESULTS_DIR/logs/driver.log"

DRIVER_EXIT=$?
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "=========================================="
echo "  LDA Computation Complete"
echo "=========================================="
echo "  Driver exit code: $DRIVER_EXIT"
echo "  Wall time used:   $((ELAPSED / 60))m ${((ELAPSED % 60))}s"

# ── Shutdown Ray ────────────────────────────────────────────────────────────────
echo "[$(date)] Stopping Ray..."
ray stop --address "$RAY_HEAD_ADDRESS" 2>/dev/null || true
kill $RAY_HEAD_PID 2>/dev/null || true

# ── Final report ────────────────────────────────────────────────────────────────
echo ""
echo "=== Task Status ==="
python -c "
import sqlite3
db = '$LDA_RESULTS_DIR/lda_tasks.db'
conn = sqlite3.connect(db, timeout=30)
c = conn.cursor()
c.execute('SELECT status, COUNT(*) FROM tasks GROUP BY status')
for s, n in c.fetchall(): print(f'  {s}: {n}')
c.execute('SELECT file_path, error FROM tasks WHERE status=\"failed\" LIMIT 5')
for fp, e in c.fetchall(): print(f'  FAILED: {fp}: {e}')
conn.close()
"

echo ""
echo "=== Output Files ==="
N_OUT=$(ls "$LDA_RESULTS_DIR"/topics_*.parquet 2>/dev/null | wc -l)
echo "  Topic files: $N_OUT"
ls -lh "$LDA_RESULTS_DIR"/topics_*.parquet 2>/dev/null | head -5

echo ""
echo "=== Logs ==="
ls -lh "$LDA_RESULTS_DIR/logs/"

echo ""
echo "Done at $(date). Total elapsed: $((ELAPSED / 60))m ${((ELAPSED % 60))}s"
echo "=========================================="
