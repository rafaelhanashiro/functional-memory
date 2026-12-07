#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --open-mode=append
set -euo pipefail

ROOT=${1:?experiment worktree}
COMMIT=${2:?launch commit}
RUN_ID=${3:?registered evaluation}
PARENTS=${4:?directory containing the three parent runs}
cd "$ROOT"
STUDY=experiments/transformer_pp
RUN="$STUDY/runs/$RUN_ID"
python3 scaffolds/launch/frozen.py check --launch-commit "$COMMIT" --experiment transformer_pp --scaffold transformer
git cat-file -e "$COMMIT:$RUN/config.yaml"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
source scaffolds/transformer/launchers/kennel_runtime.sh
PYTHON="$ROOT/scaffolds/transformer/$TRANSFORMER_ENVIRONMENT_DIR/bin/python"
CUDA_HOME="$(transformer_cuda_home "$PYTHON")"
export CUDA_HOME TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas" TRITON_PTXAS_BLACKWELL_PATH="$CUDA_HOME/bin/ptxas"
SIGNED_TMPDIR="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/signed-values-${SLURM_JOB_ID}.XXXXXX")"
export TMPDIR="$SIGNED_TMPDIR"
finish() {
    code=$?
    trap - EXIT
    rm -rf -- "$SIGNED_TMPDIR"
    "$PYTHON" -m scaffolds.launch.finalize --run "$RUN" --exit-code "$code" || exit 1
    exit "$code"
}
trap finish EXIT

"$PYTHON" - "$RUN" "$COMMIT" "$PARENTS" <<'PY'
from datetime import UTC, datetime
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from scaffolds.launch.frozen import frozen_hash
from scaffolds.records import load_run, update_record

run = Path(sys.argv[1])
record = load_run(run)
if hashlib.sha256((run / "config.yaml").read_bytes()).hexdigest() != record["config"]["sha256"]:
    raise ValueError("Evaluation recipe does not match its registered SHA")
runtime = {
    "started_utc": datetime.now(UTC).isoformat(), "slurm_job_id": os.environ["SLURM_JOB_ID"],
    "source_commit": sys.argv[2], "parent_run_root": str(Path(sys.argv[3]).resolve()),
    "partition": os.environ["SLURM_JOB_PARTITION"], "node": os.uname().nodename,
    "gpu_count": 1, "gpu_type": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip(),
    "optimizer_updates": 0,
    "frozen_execution_sha256": frozen_hash(Path.cwd(), sys.argv[2], "transformer_pp", "transformer"),
}
update_record(run, {"status": "running", "runtime": runtime, "source_commit": sys.argv[2],
                    "frozen_execution_sha256": runtime["frozen_execution_sha256"],
                    "attempts": [*record.get("attempts", []), runtime]})
PY
"$PYTHON" -m experiments.transformer_pp.evaluate_signed_values --run "$RUN" --parent-runs "$PARENTS"
"$PYTHON" - "$RUN" <<'PY'
import json
import sys
from pathlib import Path
from scaffolds.records import capture_artifacts, update_record
run = Path(sys.argv[1])
if json.loads((run / "completion.json").read_text())["status"] != "complete":
    raise ValueError("Missing completed evaluation")
update_record(run, {**capture_artifacts(run), "status": "complete", "error": None})
PY
