#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --open-mode=append
#SBATCH --requeue
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run="$1"
parent="$2"
commit="$3"
python3 scaffolds/launch/frozen.py check --launch-commit "$commit" --experiment transformer_pp --scaffold transformer
export PYTHONPATH="$PWD" JAX_PLATFORMS=cuda OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled
source scaffolds/transformer/launchers/kennel_runtime.sh
py="$PWD/scaffolds/transformer/$TRANSFORMER_ENVIRONMENT_DIR/bin/python"
CUDA_HOME="$(transformer_cuda_home "$py")"
export CUDA_HOME TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas" TRITON_PTXAS_BLACKWELL_PATH="$CUDA_HOME/bin/ptxas"
TMPDIR="$(mktemp -d "/tmp/query-replay.$SLURM_JOB_ID.XXXXXX")"
export TMPDIR JAX_COMPILATION_CACHE_DIR="$PWD/.cache/transformer_pp/jax" XDG_CACHE_HOME="$PWD/.cache/transformer_pp/xdg"
trap 'rm -rf -- "$TMPDIR"' EXIT
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader
"$py" - "$run" "$parent" "$commit" <<'PY'
import datetime, os, socket, sys
from pathlib import Path
from scaffolds.launch.frozen import frozen_hash
from scaffolds.records import load_run, update_record, validate_record
run, parent, commit = sys.argv[1:]
record = load_run(run)
validate_record(run)
if record["status"] == "complete":
    raise RuntimeError("Already complete")
attempt = dict(slurm_job_id=os.environ["SLURM_JOB_ID"], slurm_restart_count=int(os.getenv("SLURM_RESTART_COUNT", 0)),
               slurm_partition=os.environ["SLURM_JOB_PARTITION"], host=socket.gethostname(),
               launch_commit=commit, gpu_type="B300", gpu_count=1, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
update_record(run, dict(status="running", source_commit=commit, attempts=[*record.get("attempts", []), attempt],
    frozen_execution_sha256=frozen_hash(Path.cwd(), commit, "transformer_pp", "transformer"),
    runtime=dict(attention_backend="mosaic", cuda_environment=os.environ["TRANSFORMER_CUDA_ENVIRONMENT"],
                 parent_run_id=Path(parent).name, gpu_type="B300", gpu_count=1)))
PY
rc=0
"$py" -m experiments.transformer_pp.query_spike_replay "$run" "$parent" "${@:4}" || rc=$?
"$py" - "$run" "$rc" <<'PY'
import datetime, json, sys
from pathlib import Path
from scaffolds.records import capture_artifacts, load_run, update_record
run, rc = Path(sys.argv[1]), int(sys.argv[2])
attempts = load_run(run)["attempts"]
attempts[-1].update(exit_code=rc, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
if not rc:
    events = [json.loads(line)["event"] for line in (run / "metrics.jsonl").read_text().splitlines()]
    (run / "completion.json").write_text(json.dumps(dict(events=len(events), final_event=events[-1]), indent=2) + "\n")
update_record(run, dict(status="failed" if rc else "complete", attempts=attempts, checkpoint_retention="none",
                        retained_best_checkpoint_step=None, selected_checkpoint=None,
                        **capture_artifacts(run, include_log=True, diagnostic_checkpoints=[])))
PY
exit "$rc"
