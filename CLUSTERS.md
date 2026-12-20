# Cluster reference

Last checked: **2026-09-22**. Kennel details combine the supplied wiki PDFs with
live Slurm checks; ORCD details come from its official documentation, without a
live account check. Recheck limits before launching a large sweep.

Each experiment has one home cluster. Record its cluster and artifact paths in
provenance; Git shares code and small results, not checkpoints or datasets.
See [AGENTS.md](AGENTS.md) for retention and migration rules.

## Kennel (CSAIL)

- **Login:** `ssh rafah@kennel.csail.mit.edu`. The login node has no GPUs;
  run experiments through Slurm, not directly on compute nodes.
- **Repository:** `/data/cl/u/rafah/home/projects/functional-memory`.
- **Datasets:** `/data/cl/u/rafah/home/datasets` (alongside `projects`);
  packed FineWeb is in `fineweb_12b`, and the first appearance of each of its documents of at
  least 16,384 tokens, one per row with its stream position, is in
  `fineweb_12b_long_documents_seq16385` (see its README). Their manifests and construction are
  in [`scaffolds/transformer/data/corpora/`](scaffolds/transformer/data/corpora/README.md).
- **Storage:** keep persistent files on NFS under `/data/cl/u/rafah`.
- **Artifact root:** the primary checkout; retained checkpoints and logs live in
  `experiments/<study>/runs/<run_id>/` there.
  Avoid AFS for jobs because authentication expires. `/data/cl/scratch` is
  expendable; node-local `/scratch` is for temporary, I/O-heavy data.
  Current training configs read FineWeb from NFS; stage locally when needed.
- **Quota:** personal quota and backup coverage are unverified. `df` reports
  filesystem free space, not a guaranteed personal allocation.

| Partition | Time limit | Use |
| --- | --- | --- |
| `debug` | 2 hours | Quick checks; at most 2 GPUs per user |
| `standard` | 24 hours | Normal jobs; at most 2 GPUs per user |
| `long` | 7 days | Additional normal capacity and longer jobs, within the live allowance |
| `sweep` | 7 days | Overflow after the permitted `standard` and `long` allowances are used |

GPU types currently include A6000, A100, H100, B200, and B300; use `sinfo` to inspect
nodes before choosing hardware. On 2026-09-22 they were: `akita` 8×B300;
`dogo` and `mastiff` 8×H100 each; `collie` 2×A100 and `samoyed` 10×A100;
`doodle` 9×A6000 and `terrier` 10×A6000. `shiba` (8×B200 with 180 GB, compute capability
10.0, in `standard`, `long`, `sweep`, and `debug`) appeared by 2026-10-27. Nodes define no
Slurm features, so accept several GPU types by requesting `--gres=gpu:N` and excluding the
other types' nodes; A6000 training is markedly slower in this project's tests. The
transformer launcher's `GPU_TYPES` argument defaults to `B300,H100` and its default
`--exclude` lists `shiba`, so a job granted a B200 exits within seconds unless its submission
lists `B200` in `GPU_TYPES` and drops `shiba` from `--exclude`. B200 runs in the CUDA 13
environment, like B300 (below). B200 qualification covers the blocked backend's causal strips with
per-degree score biases
([validation](scaffolds/transformer/validation/README.md#b200-and-the-score-bias-causal-strips-2026-11-11))
and Mosaic's transformed query-polynomial kernels, including softplus with query SoS cores
([validation](scaffolds/transformer/validation/README.md#softplus--query-sos-on-mosaic-b200-kernels-2026-11-13)).
Each production allocation still requires its full-model pilot and checkpoint-resume acceptance.
General priority is `debug > standard > long > sweep`.
Use periodic checkpoints and `--requeue`. Live `standard`/`long` grace time is
60 seconds (the supplied PDFs say 120); `sweep` has no grace period. A job whose
node fails (`NODE_FAIL`, node `NOT_RESPONDING`) stays `COMPLETING` until Slurm reaps
it and then requeues under its old job ID, so `scancel` it before resubmitting its
run; otherwise two jobs train the same run directory. A GPU that stops responding
(`nvidia-smi`: "Unknown Error") hangs its job until the stall check requeues it, and
Slurm can hand the same free GPU to the requeued job, so exclude the node until the GPU
is reset. `mastiff`'s H100 at bus `41:00.0` did this on 2026-11-05; the node's reboot on
2026-11-06 restored it (no uncorrected ECC errors or pending row remaps). On 2026-11-10
two jobs failed within seconds on a `mastiff` H100 with `CUDA_ERROR_ECC_UNCORRECTABLE`
when JAX opened the device (UUID `GPU-86f64c73-c368-bcfb-49e5-6f24ab5eb7a5`); Slurm keeps
granting the idle GPU, so a job that lands on it fails at start-up until the admins reset it. On
2026-11-11 a one-GPU probe on `mastiff` was granted it as index 1 (bus `41:00.0`), the lowest free
index, so single-GPU jobs there land on it first; exclude `mastiff` for one-GPU jobs until it is reset.
On 2026-11-20 JAX could not initialize CUDA (`CUDA_ERROR_UNKNOWN`) on `mastiff` for two one-GPU jobs,
one of them on bus `A1:00.0`, the GPU a one-GPU job is granted on the idle node; exclude `mastiff` for
every job until the admins check it.
On 2026-11-15 `dogo`'s H100 at bus `A3:00.0` (UUID `GPU-355f34a2-be0c-ba44-022b-1a056f643b80`, Slurm
GPU index 4) failed CUDA initialization under JAX with `CUDA_ERROR_UNKNOWN`, although `nvidia-smi` showed
no uncorrected ECC errors or pending remaps; one-GPU jobs granted it fail at acceptance within seconds,
before any update (six did that day). Until the admins reset it, hold it with a one-GPU placeholder job on
`dogo` that keeps its GPU only when JAX fails to initialize it, or exclude `dogo` for one-GPU jobs. Submit the
placeholder to `standard`: our own `standard` job could preempt a `long` placeholder and land on the failing GPU.
It counts toward the two-GPU `standard` cap, so while it waits keep one of our `standard` GPUs free; at the cap it
cannot start, and the failing GPU goes to the next job placed on `dogo`.
On 2026-12-06 Slurm's GPU index 4 on `dogo` was the H100 at bus `23:00.0`, which initialized and computed
under JAX; check a granted GPU's bus before treating it as the failing `A3:00.0`.
On 2026-12-06 JAX could not initialize `doodle`'s A6000 at bus `1D:00.0` (Slurm GPU index 0):
`cuInit` returned `CUDA_ERROR_UNKNOWN` while `nvidia-smi` answered, and JAX fell back to CPU. `terrier`'s
A6000s, with the same driver (620.70.10), initialized.
On 2026-12-06 `/usr/local/etc/slurm.conf` on `dogo` and `mastiff` was readable by root only (`-rw-------`;
`akita` and `shiba` keep `-rw-r--r--`). Jobs there get `SLURM_CONF` pointing at it, so `scontrol` fails inside
them with "Permission denied". `kennel.sbatch` reads the job's allocation with `scontrol show job` before
acceptance, so its jobs on those nodes fail within two seconds; launchers that never call `scontrol` still run.
Until the admins restore read access, train H100/B200-only mechanisms on `shiba`.
On 2026-11-20 `mastiff`'s H100 at bus `21:00.0` (UUID `GPU-cea82b77-b090-2e61-f425-c4b1608e8739`, Slurm GPU
index 7) failed the same way (`cuInit` `CUDA_ERROR_UNKNOWN`, with `nvidia-smi` answering); it was the node's only
idle GPU, so a one-GPU job on `mastiff` lands on it while the other seven are busy.
A GPU node's NVIDIA user-space libraries must match its loaded kernel module: otherwise every new GPU process fails
(`nvidia-smi` prints "Failed to initialize NVML: Driver/library version mismatch" and exits 18), so the launcher stops
at its GPU query within seconds, while running jobs are unaffected. A CPU-only job checks a node:
`srun -p standard -w <node> -c 1 --mem=1G -t 2 nvidia-smi -L` answers "No devices found." when its libraries match the
module. On 2026-12-01 `akita`, `dogo` and `shiba` (and from 2026-11-30 `doodle` and `terrier`) matched with their
system libraries, so jobs carry no library override. Where a node's libraries run ahead of its module, put the
module's own libraries first on the library path:

```bash
sbatch --export=ALL,LD_LIBRARY_PATH=/data/cl/u/rafah/home/.cache/nvidia-driver-libs/620.70.06 ...
```

The directory holds Ubuntu's `libnvidia-compute`, `libnvidia-cfg1` and `libnvidia-gpucomp` 620.70.06-1ubuntu1
packages, unpacked (the `.deb` files are in its `debs/`), which match the 620.70.06 module alone: on a node whose
libraries already match its module the override is the mismatch, and jobs carrying it exit 18 at their GPU query.

**Scheduling policy:** use the full permitted `standard` and `long` allowances before
`sweep`. Prefer `standard` for jobs that fit its time limit and use `long` capacity
too; submit only overflow to `sweep` once the applicable higher-priority allowances
are allocated or committed to eligible jobs. Before each batch of submissions,
inspect the user's running and queued GPU requests across worktrees and the live
partition, QoS, and account limits. A busy cluster or a pending `Priority` reason does
not itself justify choosing `sweep`. A scientific sweep can run in `standard` or
`long`. Do not apply a blanket `--nice=1000` penalty; leave `nice` at its default
unless deliberately ordering jobs.

The QoS check on **2026-12-06** found `standard` capped at two GPUs per user
(`sacctmgr show qos standard`: `gres/gpu=2`, as for `debug`). The partition check on
**2026-10-23** found its 24-hour limit and priority tier 4; `long` has a seven-day limit and tier 2, and
`sweep` has tier 1. No numeric `long` GPU allowance was verified: the partition
references a `long` QoS not listed by `sacctmgr show qos`, so recheck the live limits
instead of assuming a cap or unlimited capacity. Useful checks are:

```bash
squeue -u "$USER" -o '%.18i %.12P %.9T %.22b %.40R'
scontrol show partition standard
scontrol show partition long
sacctmgr show qos format=Name,MaxTRESPerUser,MaxJobsPerUser,MaxSubmitJobsPerUser
sacctmgr show assoc where user="$USER" format=Cluster,Account,User,Partition,QOS,DefaultQOS,MaxTRESPerJob,MaxJobs,MaxSubmitJobs
```

Training runs default to one GPU, with independent runs scheduled separately.
`scaffolds/transformer/launchers/kennel.sbatch` defaults to `--partition=standard,long`,
a 24-hour allocation, and `--gres=gpu:1`; its `GPU_COUNT` argument defaults to 1.
Request `--partition=long` and a suitable limit explicitly for allocations longer
than 24 hours. Preserve the global batch through gradient accumulation.
An explicit multi-GPU run must set both the Slurm GPU request and `GPU_COUNT` to
the same count; use it only when requested or needed to fit the model.
The Kennel launcher reads the granted wall-clock limit from `scontrol show job`
and passes it to acceptance as `TRANSFORMER_ALLOCATION_SECONDS`. Acceptance uses
that limit instead of the adapter's fallback budget. ORCD keeps the adapter's
qualification horizon because training intentionally resumes across allocations.

### Kennel transfer policy

The shared launcher helper `scaffolds/transformer/launchers/kennel_runtime.sh`
selects `TRANSFORMER_HOST_STAGING=1` and `NCCL_P2P_DISABLE=1` for A100/A6000
allocations. A6000 also defaults to `XLA_PYTHON_CLIENT_MEM_FRACTION=0.90`.
Explicit environment settings can override these choices for isolated diagnostics.
The shared runtime owns placement and replica verification; model and optimizer
code do not select hardware policy.

Kennel launchers default to `XLA_PYTHON_CLIENT_PREALLOCATE=false` and preserve
explicit allocator settings supplied with `sbatch --export`. Acceptance records
the resolved preallocation setting and memory fraction and qualifies that runtime.

Kennel and ORCD launchers put disposable compiler and test-capture temporary files
in a unique job directory under `SLURM_TMPDIR` or `/tmp`, and remove it at exit.
Using NFS for these files can leave processes waiting on NFS RPCs with an idle GPU,
and inside the worktree a test's scratch study is recorded with paths relative to
the checkout, which the records cannot resolve again.
Recipes, training logs, metrics, environments and persistent compilation caches
stay in the worktree on NFS. ORCD storage is unchanged.

### Kennel checkpoint storage

New runs through the shared Transformer, Electricity and ETTh1 Kennel launchers
use `scaffolds/launch/kennel_checkpoints.sh` and `kennel_checkpoints.py`.
The run's ignored `checkpoints` and `.runtime` links point into the private
`/data/cl/scratch/rafah/functional-memory/<study>/<run_id>/` directory.
This covers production and acceptance pilot saves. Requeues on other nodes
use the same files. The worktree holds the training log, configuration,
measurements and execution record. [CSAIL excludes shared scratch from
snapshots and backups](https://tig.csail.mit.edu/data-storage/nfs/snapshots/).
On home, a deleted checkpoint still counts against quota while a snapshot references it.

Check `df -h . /data/cl/scratch/rafah` before launch. Allow up to three ordinary
states per concurrent run (latest, best, incoming), plus any captures, pilots and
retained models. Monitor both filesystems during a sweep. Free space is shared.
Use the normal submission for disposable runs. When weights are canonical
or needed by a later job, add `--export=ALL,KENNEL_KEEP_CHECKPOINTS=1` to that
job's first `sbatch` command. Combine it with any other settings in one
`--export` option. The decision is recorded in `record.json` under `kennel_scratch`
and survives requeue. Explicit terminal retention and gradient-event capture
also protect the state for review. Use separate arrays for different retention.

The worker prunes superseded saves during training. After the last evaluation
the launcher verifies the selected checkpoint and completed measurements before
discarding disposable weights. The record then has `checkpoint_retention: "none"`
and no selected checkpoint. The raw best step remains in the validation output.
Failed or interrupted jobs retain their state. Resolve a missing mount, invalid
link or missing step before resubmission. If scratch was purged, recover from a
verified copy or allocate a fresh run ID. Use the original worktree and launcher
for existing runs. Never redirect a queued or running sweep in place.

At close-out, transfer kept weights to the primary run's `checkpoints/<step>`
when home has room. For a cross-filesystem move stage the actual files, verify
them against the recorded file list and hashes, repoint the descriptors and
run `python -m scaffolds.records validate experiments/<study> <run_id> --checkpoint-hashes`
before removing the source. If delayed, leave the verified files on shared
scratch and preserve their absolute paths and a working link in the primary run.
Remove disposable links and temporary acceptance output only after the jobs are inactive.

### Kennel CUDA environment

Node CUDA toolkits differ: on 2026-09-24 `dogo` had CUDA 12.6 in `/usr/local/cuda`
and `akita` CUDA 13.0. jaxlib assembles Triton custom-call PTX with that `ptxas`
unless `CUDA_HOME` names another toolkit; `scaffolds/transformer/launchers/kennel.sbatch`
points it at the toolkit inside the selected environment (`nvidia/cuda_nvcc`, CUDA 12.9,
or `nvidia/cu13`, CUDA 13.2), since 12.6 rejects Triton's PTX. Triton 3.7 picks its PTX
version from its bundled assembler (CUDA 13.1 for Blackwell, PTX 9.1), which CUDA 12.9's
`ptxas` rejects, so the launcher also sets `TRITON_PTXAS_PATH` and
`TRITON_PTXAS_BLACKWELL_PATH` to the environment's `ptxas`.

cuBLAS 12.8–13.1 has an NVIDIA bug on Blackwell: some kernels free tensor memory twice,
which can silently corrupt data when a cuBLAS kernel runs concurrently with another
kernel. Blackwell jobs (B200 and B300) therefore use a second environment from the same
lock: `.venv-cuda13` (extra `cuda13`: JAX's CUDA 13 plugin, CUDA 13.2, cuBLAS 13.2.2.2, and
the same cuDNN 9.22.0.52 as the CUDA 12 environment). `kennel_runtime.sh` selects it on B200
and B300 and the CUDA 12 `.venv` on every other GPU, and runs record the choice as
`TRANSFORMER_CUDA_ENVIRONMENT`; a run requeued between Blackwell and H100 changes environment
with its hardware. CUDA 13 needs driver >= 580: `akita` had 580.126.20 on 2026-10-15 and
`shiba` 580.196.07 on 2026-11-11, while `dogo` had 560 (CUDA 12.6) on 2026-10-04, so H100
stays on CUDA 12, where the bug does not apply. Sync both environments in every worktree that
may run on Blackwell:

```bash
uv sync --project scaffolds/transformer --locked --extra cuda --link-mode hardlink
UV_PROJECT_ENVIRONMENT=$PWD/scaffolds/transformer/.venv-cuda13 \
  uv sync --project scaffolds/transformer --locked --extra cuda13 --link-mode hardlink
```

On CUDA 12, B300 runs stopped on infinite gradient norms at finite losses, also with
the gradient all-reduce on the compute stream (`--xla_gpu_disable_async_collectives=ALLCOLLECTIVES`,
still set on B300 at no measurable cost, and on B200) and on a single GPU; a checkpoint that failed
twice on CUDA 12 replayed cleanly twice on CUDA 13. On B300 the cuDNN softmax rejects
width 256 with `d_qk != d_v`, and FLA's Gated DeltaNet kernel crashes at width 128 in
float32 in either environment. Evidence is in
[`scaffolds/transformer/validation/README.md`](scaffolds/transformer/validation/README.md#b300-cuda-13-environment).

The retained joint-sweep checks cover all 20 B300 and host-staged A6000
configurations and 16 new H100 configurations. On `samoyed`, direct peer transfers
corrupted replicas and batches; the host-staged A100 pilot passed training,
evaluation, and fresh-process resume for `d_K=8,m=4`. This does not qualify the
remaining A100 grid or a new attention mechanism. Evidence and limitations are
recorded in `scaffolds/transformer/validation/README.md`.

### Monitoring selected runs

`scaffolds/launch/run_monitor.py` is a lightweight, read-only observer for explicitly
selected runs. It combines canonical records with `squeue` and `sacct`, follows the
latest submission through retries, and queues significant updates to an existing
Codex chat with `codex queue --thread <id> --message <text> --resume`. Delivery
depends on the user's Codex daemon and account remaining available; a successful
queue command with a resume warning is recorded as unconfirmed, not as a resumed
agent. Verify a real delivery when installing a monitor.

Keep its JSON configuration, lock, state and log outside the repository. Required
configuration keys are `thread_id`, `state_path`, `codex`, `end_utc` (UTC ISO8601)
and `runs`, whose entries have absolute `path` and optional `label` and
`control_run_id`. Validate observations with:

```bash
python3 -m scaffolds.launch.run_monitor --config /absolute/monitor/config.json --dry-run
```

After testing, cron can invoke a frozen copy of the standard-library helper every
five minutes on the login node; no GPU allocation is needed. The observer reports
state changes, failures, stalls and six-hour progress summaries, with duplicate
suppression. By default, training inactivity is flagged after 20 minutes and
acceptance inactivity after 60 minutes. Failed runs stay observed for retries.
Monitoring disables itself after both selected runs complete or its configured
deadline, after queuing the corresponding update; remove its owned cron entry
when disabled. Record the installed helper's source hash beside its configuration.

## ORCD / Engaging (MIT)

- **Login:** `ssh rafah@orcd-login.mit.edu`, using MIT authentication/Duo.
  See the [SSH guide](https://orcd-docs.mit.edu/accessing-orcd/ssh-login/).
- **Paths:** record the current checkout and dataset paths in each experiment.
  Packed FineWeb is at `/home/rafah/projects/ofm/datasets/fineweb_12b`; its train
  and eval manifests match Kennel's `fineweb_12b` byte for byte (checked 2026-09-28).
- **Execution storage:** `/home/rafah` has held training checkpoints to its quota
  before. Put experiment worktrees under `/orcd/pool/006/rafah/functional_memory/worktrees/`
  with `UV_CACHE_DIR=/orcd/pool/006/rafah/.cache/uv`, so hardlinked environments
  and checkpoints share the pool filesystem.
- **Artifact root:** `/orcd/pool/006/rafah/functional_memory/artifacts`, outside any
  worktree, because the primary checkout (`/home/rafah/projects/functional_memory`)
  is on `/home`. Retained checkpoints and logs live in
  `experiments/<study>/runs/<run_id>/` there; it shares the worktrees' filesystem, so
  completion moves are renames.

| Storage | Documented default quota | Intended use / backup |
| --- | --- | --- |
| `/home/rafah` | 200 GB | Code and important files; snapshots |
| `/home/rafah/orcd/pool` | 1 TB | Larger datasets; no backup |
| `/home/rafah/orcd/scratch` | 1 TB | Active-job data; no backup |

Check **your actual usage and quota** with `cat ~/orcd/.quota` (updated every
30 minutes). Scratch may be deleted after six months without logging in;
keep retained checkpoints in durable storage with a backup plan.
Source: [filesystems](https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/).

| GPU partition | Documented time limit | Base GPU allowance |
| --- | --- | --- |
| `mit_normal_gpu` | 6 hours | 2 GPUs |
| `mit_preemptable` | 48 hours | 4 GPUs; checkpoint and use `--requeue` |

Documented GPU types include L40S, A100, H100, and H200, depending on partition.
Account/group entitlements may differ; verify before submitting. Live QOS limits
on 2026-09-28 (`sacctmgr show qos`) were per user across all jobs: 2 GPUs and 32
CPUs in `mit_normal_gpu`, 4 GPUs in `mit_preemptable`. H200 nodes have 8 GPUs,
120 CPUs, and 2 TB of memory; nodes define no GPU-type features. Sources:
[scheduler](https://orcd-docs.mit.edu/running-jobs/overview/),
[GPU requests](https://orcd-docs.mit.edu/running-jobs/requesting-resources/).
[Full documentation](https://orcd-docs.mit.edu/); help: `orcd-help-engaging@mit.edu`.

### ORCD launch policy

`scaffolds/transformer/launchers/orcd.sbatch` defaults to one H200 in either
`mit_preemptable` or `mit_normal_gpu`, whichever frees first. Its `GPU_COUNT`
argument also defaults to 1. Independent single-GPU runs let Slurm use the available
per-user capacity; explicit multi-GPU overrides must change both the resource request
and `GPU_COUNT`. Every job asks for 12 hours with `--time-min=06:00:00`.
Slurm's backfill can start the job in `mit_normal_gpu`, trimming its limit to
that partition's 6-hour maximum (on 2026-10-05 a 12-hour request with a lower
`--time-min` started there with a 6-hour limit). Ten minutes before its limit a job
requeues itself and resumes from its latest checkpoint, losing at most one checkpoint
interval. `mit_preemptable` preempts without grace time (`GraceTime=0`) whenever a
higher-tier job needs the node, which also loses up to one checkpoint interval;
`mit_normal_gpu` never preempts. On 2026-10-08 and 09, GPU 0 of `node3009` and of
`node3209` (8×H100 each) ran at 90–93°C, throttled to 345 MHz, and slowed 2-GPU jobs
about 3.5×; exclude both until they are repaired. On 2026-10-29 an H100 of `node2900`
ran at 86°C under thermal slowdown at 540 MHz and slowed a one-GPU 200M run about
2.6×; exclude it as well. On 2026-12-06 `node2435` ran a one-GPU run of the 15-layer width-896 shape at
3–6 s/update with a 35–50 s stall about every 15 updates, against 2 s/update elsewhere, and CPU acceptance tests
about 12× slower, probably from slow filesystem I/O; exclude it too. On 2026-12-07 `node4109` ran a one-GPU run of
that shape at 9.7 s/update, against 6.3 s/update for the same run on `node2901`, and on 2026-12-08 at 6.3 s/update
again; its slowdown comes and goes, so excluding it is optional. The 2×H100 NVL nodes (`node1708`,
`node1709`) train the 200M recipe about 1.6× slower than H100 80GB HBM3.
A requeue or preemption resets the job's submit time and with it its queue age, so
later runs of the same sweep can overtake it. H200 uses direct device transfer. ORCD nodes
keep Linux's default `vm.max_map_count` of 65,530 memory mappings per process, which
one-process JAX test stages reach without the cache clearing in
`scaffolds/transformer/tests/conftest.py`. Order a
sweep's runs with `sbatch --nice`: 1000 priority points equal about 8 hours of queue age.

Acceptance shares passed test stages through the worktree's
`.cache/<study>/acceptance-tests/`, so a sweep runs each selection of CPU and GPU tests
once per source commit, environment, runtime, and GPU model (H100 SXM and NVL apart);
every run still performs its own initialization check, pilot, and resume in its
allocation, and repeats them when a requeue lands on another GPU model.

## Everyday use

```bash
sinfo -o '%P %l %G'                         # Partitions, time limits, GPU types
scontrol show partition standard           # Kennel; substitute an ORCD partition there
squeue -u "$USER"                           # Your queued/running jobs
sacct -j JOB_ID -o JobID,State,Elapsed,ExitCode
```

Submit from the experiment's worktree after syncing that worktree's own environment
(`uv sync --project scaffolds/<capability> --locked --link-mode hardlink`). Environments
and caches stay outside Git; never modify an environment while jobs use it. Transformer
experiments submit `scaffolds/transformer/launchers/kennel.sbatch` with their study’s
acceptance module; each README gives the exact command.

Both Transformer launchers end a job whose `training.log` has not grown for 20 minutes
(set `TRANSFORMER_STALL_MINUTES` when submitting to change it), well above normal
silences such as the first update's compilation (at most 3.5 minutes, for Gated
DeltaNet). A GPU that fails, for example by running out of memory, can otherwise leave
its data-parallel peer waiting in a collective until the time limit, and a rare kernel
deadlock can freeze a GPU. The job logs `nvidia-smi` state, exits with code 124, and
requeues; the run resumes from its latest checkpoint and its record lists the stalled
attempt. A run's third stall is recorded as `failed` with a stall error and not requeued,
since repeated stalls point to a fault a requeue may meet again: resubmit it, excluding
the node if its GPUs were at fault.

To move an experiment, transfer required artifacts separately (for example with
`rsync`), verify checksums, recreate the environment, and update provenance before
resuming. Keep the original artifacts until the transferred copy is verified.
