# C5: a bounded training pilot on Oscar

**Historical run:** C5 used the original four equal quotas. The subsequent
[sampling correction](sampling-v2.md) changes future runs, without revising the
measurements below. Reproduce C5's evidence audit from its preserved `fc22e49`
checkout; current code requires a new versioned sampling plan.

**Status, 2026-11-08: C5 complete. All engineering gates passed.**
Job 8652037 completed the single-GPU checks; 8652200 passed the tiny-set gate
after 300 updates. Many library files disappeared from the scratch environment
after its successful validation. The cause is not established. Job 8652201
failed at Python startup; stage pilot 8652202 was stopped and preserved. The
same locked runtime was recreated and validated in a new Oscar home environment.
Retry 8654183 passed all two-GPU checks; 8654184 completed the stage sequence.
Existing environments were not overwritten. All 32 accepted checkpoint artifacts
passed the independent BRUX integrity and consistency audit. The
[completion record](c5-validation-2026-11-08.json) binds the inputs, jobs, runtime,
tests and archived evidence. The failed/interrupted attempts remain recorded.
MC optimizer updates in these jobs are C5 diagnostics, not C6 production.

The user authorized C5 on November 8. Development and data preparation stay on
BRUX. Actual MC training, including the tiny-set diagnostic, runs on Oscar.
The implementation is in [`spanet_reco.pilot`](../../src/spanet_reco/pilot).
It calls the frozen C3 model and C4 training engine without changing either.
BRUX preparation passed 37 tests: eight pilot tests, ten C4 engine tests and
nineteen native-model tests. The pilot tests use synthetic optimizer examples;
their CPU results do not close the GPU gates. Six additional report tests reject
incomplete histories, nonfinite eligible losses and altered input records.

```mermaid
flowchart TD
    P[BRUX: freeze pilot rows and transfer lists] --> A[Oscar: authenticate and stage inputs]
    A --> E[Recreate pinned environment; verify files]
    E --> G[One GPU: float32 and AMP, restart, inference]
    G --> O[One GPU: memorize 48 training events]
    O --> S[Four training stages and paired controls]
    G --> D[Two GPUs: NCCL reduction and restart]
    S --> R[Review losses, validation, memory, speed and sampling]
    D --> R
    R --> C[C5 evidence review; C6 remains separate]
```

## Fixed populations and limits

- The model retains ten jets, an unordered W pair, two W classes and five
  extra-b bins: **0, 1, 2, 3, ≥4**. C2 features, labels, weights and splits remain
  unchanged. Unknown count is still independently masked.
- Tiny-set learning uses **48 real, fully matched training events**, sixteen
  from each source. Both classification labels are known and all task weights
  are positive. The fixed sample has 32 TT2Q and 16 TTCB labels; count bins are
  29 zero and 19 two. This sample cannot establish learning in bins 1, 3 or ≥4.
  The full stage sampler retains the observed ≥4 population. No examples are
  fabricated for absent odd bins.
- Monitoring uses **2,048 validation events per source**, sampled uniformly
  without replacement from the existing validation split, without selecting by
  truth. The 6,144 rows are read once and held in CPU memory for this pilot.
  Validation never supplies training gradients. These are monitoring results,
  not the C7 physics benchmark.
- Transfer lists contain the **314 training/validation physical shards**,
  **51,790,427,799 bytes**, plus small C2 evidence and the 418 MB row index.
  They omit physical test shards and all aggregate virtual HDF5 files.
  Test-split metadata remains in the original frozen manifest.

The actual reference lists and file lists are in
`outputs/c5-plan-20261108-v1`. The plan hash is
`ed469f51ed533fe7d7450e8f5347e93d37a928c4c1fe03cac5ea4a580ccaea7c`.
It binds C4's index, the exact C3 specification and resolved environment.
The loader rejects altered plans, crossed splits and mislabeled source lists.

## Experiments and gates

| Experiment | Fixed work | Required result |
| --- | --- | --- |
| GPU correctness | Float32 and float16 AMP; optimizer-boundary, mid-accumulation and final-backward checkpoints | Finite eligible losses; identical saved/continued state and RNG; observable-only inference reload parity |
| Tiny-set learning | Random joint model; 48 events repeated; at most 2,000 updates; inspect every 25 | At least 95% C2-weighted accuracy for both branches, both classifiers and the complete four-jet assignment |
| Stage sequence | 40 background-pretraining updates, 20 adaptation updates, 40 head-warmup updates | Successful updates, finite objectives, strict stage transfer, unchanged frozen backbone and buffers during warmup |
| Paired controls | 40 updates each for joint, classifier-only, frozen-classifier and reconstruction-only | Same warmed parent and sampled event schedule; independently recorded costs and monitoring metrics |
| Two GPU workers | NCCL loss/gradient oracle with empty local tasks; same six restart checks | Correct gradient SUM, globally unused gradients remain absent, synchronized parameters, restart and reload parity |

The stage pilot performs **260 successful updates**, or 133,120 event draws
before any skipped AMP attempts. It retains effective batch 512, microbatch 64
and all C4 learning rates. Each `run_updates` call permits at most twenty extra
attempts before failing. Logs retain initial AMP skips as well as successful
updates; a software exception or missed tiny-set gate is a failure, not a pass.

The tiny-set diagnostic uses effective/microbatch 48 and learning rate **3e-4
for every trainable parameter**. This deliberately speeds a memorization test.
It does not change the four-stage schedule or supply a production checkpoint.
Its optimizer state and scheduler are still saved with the artifact.

Restart tests hold worker count, precision, microbatch and GPU topology fixed.
They request deterministic algorithms, disable TF32, fix cuBLAS workspace and
use the math attention backend. An unsupported deterministic kernel must fail
visibly. CPU test success does not establish CUDA or NCCL success.

Each result records runtime/library versions, GPU/driver, job ID, code hashes,
source index and plan hash. Checkpoints retain C4's full optimizer, scheduler,
scaler, sampler, gradients and RNG state. Failure reports and update logs remain
in their original output directory; retries require a new directory.

## Measurements and decisions before C6

All accepted jobs ended with scheduler status `COMPLETED`, exit code `0:0`.
The two earlier unsuccessful attempts remain in the ledger.

| Experiment | Oscar job | Hardware | Elapsed allocation |
| --- | --- | --- | --- |
| Single-GPU correctness | 8652037 | One L40S | 80 s |
| Tiny-set memorization | 8652200 | One L40S | 110 s |
| Two-GPU correctness, retry | 8654183 | Two L40S | 81 s |
| Stages and controls, retry | 8654184 | One RTX 3090 | 30 min 48 s |

The tiny sample passed after **300 successful updates**, with two safely skipped
AMP overflow attempts. Both classifiers and the leptonic assignment reached
100% C2-weighted accuracy; the hadronic and full assignments reached **95.39%**.
These are training-set memorization scores on 48 repeated events.

The stage sequence completed all **260 updates with no AMP or empty-task skips**.
The four controls used the same warmed checkpoint and identical event schedules.
All eligible training and monitoring losses were finite. The frozen stage-2
backbone and its buffers remained exactly unchanged. Both GPU correctness jobs
passed every restart and inference check; their reduction oracles had zero
maximum absolute gradient difference.

| RTX 3090 stage | Updates | Update-loop seconds | Events/s | Peak allocated GPU MiB |
| --- | ---: | ---: | ---: | ---: |
| Background reconstruction | 40 | 58.94 | 347.5 | 167.5 |
| Signal adaptation | 20 | 46.85 | 218.5 | 167.5 |
| Frozen-backbone head warmup | 40 | 1,017.53 | 20.1 | 75.1 |
| Joint | 40 | 62.35 | 328.5 | 170.5 |
| Classifier only | 40 | 30.50 | 671.5 | 95.9 |
| Frozen classifier | 40 | 20.36 | 1,005.9 | 75.1 |
| Reconstruction only | 40 | 55.76 | 367.3 | 167.5 |

These timings include data reads inside updates. The warmup's sparse unknown-count
pool caused expensive first reads; later controls benefited from its populated
reader cache. These are not controlled hardware speed comparisons. Loading the
6,144 validation rows took **341.47 s** before training. The first warmup probe
took **86.08 s**, its repeat **0.90 s**. The complete allocation also includes
startup, probes, evaluation, checkpoint writes and shutdown; those remaining
costs were not individually timed. Peak PyTorch GPU reservation was **190 MiB**;
this excludes CUDA context and other driver allocations. Scheduler peak process
memory for the stage job was **3.65 GiB**.

The short joint run's validation full-assignment accuracies were **29.09% TT2Q,
23.49% TTBB and 8.51% TTCB**, conditional on fully matched truth. These use C2
learning weights and only 805, 706 and 735 eligible validation events respectively.
They establish neither convergence nor joint-learning benefit. Classification
monitoring and every control's before/after metrics are preserved in the results;
no C7 rejection benchmark or final-test result is claimed.

Record first/repeat reader-cache times, complete update times, events per second,
peak GPU allocated/reserved memory and process memory. The first read is **not**
a controlled cold-storage benchmark: operating-system caches are not flushed.
Report initialization, fixed-validation loading and checkpoint costs separately
from update throughput when interpreting the job's elapsed time.

The provisional unknown-count TT2Q quota is 128/512 despite only **3,250** such
training events. It cycles about every 26 batches. At the C0 production caps,
head warmup would draw that pool about 79 times and stage 3 about 1,969 times.
C5 retains the approved mixture so its behavior can be measured. Review this
exposure and per-source monitoring before freezing a C6 mixture; do not present
the sampling fractions as physical yields.

C5 uses explicit update budgets and saves every final stage. It does not select
a physics model automatically. C0's production proposal is validation every
1,000 updates, patience eight checks, and equally source-weighted full-assignment
accuracy for stage 0. Later-stage selection and a fixed-budget comparison policy
must be settled before C6. This pilot's short validation history cannot justify
a production update cap or establish the benefit of joint learning.

## Access and launch

Oscar accepted the network connection but rejected noninteractive authentication:
`Permission denied (publickey,keyboard-interactive)`. Brown password and Duo
was completed by the user in their BRUX terminal using:

```bash
bash scripts/connect_c5_oscar.sh
```

The helper creates a private, user-owned SSH connection under
`/isilon/export/home/jhuan166/Vcb/.oscar-c5-ssh`, expiring after four idle hours.
It preserves host-key verification and never saves a password. Existing SSH
configuration is not changed. This is an authentication dependency, not an
automatic approval-review rejection.

After authentication, inspect Oscar's available storage, modules, allocation
and partition access. Use a new deployment directory and new environment. The
provided Slurm defaults follow this repository's L40S template; verify them on
Oscar before submission. Transfer through the recorded file lists, verify
hashes, install the C3 environment locks with `scripts/setup_c5_oscar.sh`, and
install native SPANet from its pinned clean revision. Preserve existing Oscar
environments and historical checkpoints.

Keep the environment, extracted package cache and native SPANet source in home
or persistent data storage; use scratch for staged event files and run outputs.
Brown documents home storage as suitable for small files and scratch as subject
to deletion by last-access time; see [Oscar's filesystem guide](https://docs.ccv.brown.edu/oscar/managing-files/filesystem).
This policy is a possible explanation for the observed file loss, not proof of
the cause. The incident record and both setup attempts are retained with C5.

If an original channel archive no longer matches the C3 lock, use the verified
original package cache instead of disabling verification. The setup helper
accepts optional archive and wheel directories. The deployment used all 311
original Conda archives, verified by their locked MD5 and recorded SHA256;
the ten pinned wheels matched 313 installed C3 files byte for byte.

Commands below are run from the immutable deployed checkout. `DATA`, `INDEX`,
`PLAN` and `RUN` represent its verified Oscar paths:

```bash
mkdir -p outputs
sbatch --time=00:45:00 scripts/slurm_c5_oscar.sh checks DATA INDEX PLAN RUN/gpu-checks
sbatch --time=02:00:00 scripts/slurm_c5_oscar.sh overfit DATA INDEX PLAN RUN/tiny
sbatch --time=04:00:00 scripts/slurm_c5_oscar.sh stages DATA INDEX PLAN RUN/stages
sbatch --time=00:45:00 --gres=gpu:2 --export=ALL,C5_WORKERS=2 \
  scripts/slurm_c5_oscar.sh checks DATA INDEX PLAN RUN/nccl-checks
```

Submit the later experiments after the relevant first GPU checks pass; record
the actual jobs and dependency chain in the result ledger. Copy logs, reports
and checkpoints back to BRUX. No C6 production submission is part of C5.

## Archived evidence

The implementation run used commit `5fd42e4e26d8226ba859938ff562b7be55289ac1`.
The later setup-helper fallback and report collector did not change that run's
model, training engine or pilot code. The actual environment-recovery script is
retained separately in the deployment archive.

BRUX worktree: `/isilon/export/home/jhuan166/Vcb/worktrees/grand-network-c5-20261108`.
Under it, `outputs/c5-oscar-20261108-v1` contains accepted runs, all scheduler
logs, environment incidents, the summary and the tiny-learning PNG/PDF.
`outputs/c5-deployment-20261108-v1` contains the deployment ledger and package
checksums. These large outputs are not stored in Git; the completion record is.

On Oscar, the root is `/oscar/scratch/jhuan166/grand-network/c5-20261108`.
The accepted retry directories `runs/nccl-checks-home` and `runs/stages-home`
were copied to BRUX as `runs/nccl-checks` and `runs/stages`. The interrupted
original stage output is retained as `attempts/stages-8652202` on BRUX.

To repeat the evidence audit in the pinned C3 environment:

```bash
PYTHONPATH=src python scripts/summarize_c5_pilot.py \
  outputs/c5-oscar-20261108-v1/runs outputs/c5-plan-20261108-v1 NEW_SUMMARY.json
```

The collector refuses altered plans, missing experiments, inconsistent histories,
changed checkpoint bytes or crossed stage parents. It verifies the complete
checkpoint state and reports whether AMP skips changed control exposure.
