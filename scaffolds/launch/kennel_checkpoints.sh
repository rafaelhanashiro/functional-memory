# Keep the lock from staging through final retention. Slurm may requeue onto
# another node, so lock a persistent file on the run's home filesystem.
kennel_prepare_checkpoints() {
  local python=$1 run=$2 decision
  exec {KENNEL_LOCK_FD}>>"$run/training.log"
  flock -n "$KENNEL_LOCK_FD" || { echo "Another job owns $run" >&2; exit 1; }
  decision=$("$python" -m scaffolds.launch.kennel_checkpoints prepare "$run")
  case "$decision" in
    run) ;;
    done) exit 0 ;;
    *) echo "Invalid checkpoint preparation result: $decision" >&2; exit 1 ;;
  esac
}
