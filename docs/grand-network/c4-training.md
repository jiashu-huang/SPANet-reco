# C4: connect the data, losses and training stages

**Historical checkpoint report.** The stage-2/3 equal quotas below describe C4
and the original C5 run. The current sampler uses the November 9
[sampling correction](sampling-v2.md); the archived C4 contract and results
remain unchanged.

**C4 is complete, 2026-11-08.** B0's data and training runtime passed the BRUX
checks below. The next checkpoint, C5, runs the small training pilot on Oscar.
No MC optimizer updates or training jobs have been run.

The implementation is in [`src/spanet_reco/training`](../../src/spanet_reco/training).
The [C4 contract](../../configs/grand-network/c4-training.json) records the choices.
The C3 model and C2 event files are unchanged.
The [validation record](c4-validation-2026-11-08.json) binds the implementation,
index, tests and retained software checkpoints.

```mermaid
flowchart TD
    C2[Frozen C2 physical files] --> I[Check files; build disk index]
    I --> S[Choose the stage's event mixture]
    S --> R[Read small blocks; keep truth separate]
    R --> X[Observables enter the C3 model]
    R --> M[Truth masks and nonnegative learning weights]
    X --> L[Four independent task loss sums]
    M --> L
    L --> E[Normalize over the whole effective batch and every worker]
    E --> U[One optimizer update]
    U --> C[Save model, optimizer, sampler, RNG and pending work]
    C --> S
```

## What enters the network

Only the C2 jet and event observables enter the model. Labels, source IDs,
matching flags and event weights stay in a separate supervision record.
The W pair remains unordered. The two classifier vocabularies remain **TT2Q/TTCB**
and **0, 1, 2, 3, ≥4 extra b quarks**. Unsupported odd count bins remain present.

An unmatched event can train either classifier when that label is known.
An unknown extra-b count disables only that count loss. TTCB events also train
the count head. Signed event weights remain available as metadata; learning uses
the nonnegative weights already frozen by C2.

## Read the full dataset with bounded memory

The index covers **67,556,458 training events** and **7,436,765 validation events**
in **314 physical shards**. Test rows are excluded. Its raw row arrays occupy
**418,273,112 bytes**, about 418 MB. It stores references rather than another copy
of the observables. Preparing it checked 51.79 GB of physical files against C2's
SHA256 records.

The reader opens physical shards directly. It reads at most 4,096 rows per block
and normally retains four blocks. Missing files fail even when their rows were
cached. Changed or relocated files must pass their recorded SHA256 before use.
An extra cache holds at most 4,096 individual unknown-count background rows;
these sparse rows are reused often. Cached rows own their small arrays and do
not keep whole source blocks alive.

Within each sampling pool, a seeded permutation chooses blocks, then rows within
each block. Every pool event is visited before cycling. This is a block shuffle,
not a uniform random permutation of the entire dataset. Sampler positions and
cycle counts are recorded. C5 must measure the resulting I/O and training behavior.

## Training stages

| Stage | Events sampled | Parameters updated |
| --- | --- | --- |
| 0: reconstruction pretraining | Fully matched TT2Q and TTBB, 50:50 | Encoder and assignment branches; no event heads |
| 1: signal adaptation | Fully matched TTCB, TT2Q and TTBB, equal exposure | Encoder and assignment branches |
| 2: head warmup | Four truth strata below, including unmatched events | Event heads only; backbone parameters and normalization state fixed |
| 3: joint training and controls | Same four-stratum policy for every arm | Joint, classifier-only, frozen-classifier or reconstruction-only parameters |

Stage 0 has 23,537,776 eligible TT2Q events and 2,262,985 eligible TTBB events.
Stage 1 adds **842,700 fully matched TTCB training events**. Adaptation ends after
one signal-pool exposure, at an effective-batch boundary; the final batch can
include fewer than one extra signal quota beyond that exposure.

The proposed stage 2/3 batch has 128 events from each of these pools:

| Truth stratum | Training events |
| --- | ---: |
| TTCB, any count | 2,340,982 |
| TT2Q, zero extra quarks | 54,483,098 |
| TT2Q, at least one extra quark | 10,729,128 |
| TT2Q, unknown extra count | 3,250 |

TT2Q in this table is the truth label; both background sources can contribute.
These are learning proportions, not expected physics yields. The small unknown
pool cycles about once every 26 effective batches. Its exposure needs review in
C5. C4 retains the agreed provisional mixture. If that pool is empty in a future
version, its quota is divided equally among the other three pools. Integer
remainders rotate rather than favoring one source. A nonempty unknown-W pool
requires a new policy; the frozen C2 dataset has none.

Stage transitions transfer the specified weights and buffers, then create a
fresh AdamW optimizer and constant-rate scheduler. The joint model and three
controls fork the same warmed state. C0 learning rates, weight decay, clipping
and provisional update caps are retained.

## Losses and metrics

For each task, add `learning_weight × event_loss`, then divide by the sum of
that task's eligible learning weights. Compute the denominator over the entire
effective batch, including every microbatch and distributed worker. This avoids
giving a small microbatch the same influence as a large one.

The joint loss is `(had + lep + W + extra_b) / 4`. Reconstruction-only and
classification-only stages average their two active losses. An empty task
contributes a differentiable zero; the divisor does not shrink when labels are
missing. A completely empty effective batch skips forward evaluation, weight
decay, optimizer state changes and scheduler advance.

The assignment objective retains native SPANet's factor of two for the unordered
W pair. The adapter changes masking and reduction, while preserving native branch
cross entropy. See the pinned [native loss implementation](https://github.com/Alexanders101/SPANet/blob/46c68051fbc6178b932b8eec562c792886769511/spanet/network/jet_reconstruction/jet_reconstruction_training.py)
and [assignment cross entropy](https://github.com/Alexanders101/SPANet/blob/46c68051fbc6178b932b8eec562c792886769511/spanet/network/utilities/divergence_losses.py).

Metrics accumulate loss sums, weight sums and correct-weight sums. Unknown labels
are excluded independently. Validation runs without parameter or normalization
updates and reports each source separately. These runtime metrics use C2 learning
weights. Absolute-weight efficiency benchmarks, signed physics yields and the
inclusive/dedicated background combination remain C7 work.

## Accumulation, distributed execution and restart

The initial effective batch is 512, with microbatches of 64. A first bounded pass
computes task denominators; a second pass accumulates gradients. The implementation
then **sums** gradients across workers. It must not also be wrapped in DDP, whose
gradient averaging would apply another reduction. Globally unused parameters keep
`grad=None`, avoiding unintended AdamW decay. See PyTorch's
[distributed reduction description](https://docs.pytorch.org/docs/2.3/notes/ddp.html).

Native BatchNorm uses each local microbatch. Local microbatches must contain at
least two events. Changing microbatch or worker count can change BatchNorm and
dropout behavior, even though loss weighting remains correct. Rank-local buffers
and random states are saved. Distributed validation temporarily uses rank zero's
normalization buffers, matching the exported inference model, then restores each
rank's training buffers. CPU float32 is validated here; CUDA float16 and NCCL
remain C5 checks. Assignment branches and losses stay float32 under autocast.
Scaler updates occur once per effective batch, following the
[PyTorch accumulation guidance](https://docs.pytorch.org/docs/2.3/notes/amp_examples.html#gradient-accumulation).

A checkpoint saves model parameters and buffers, optimizer, scheduler, AMP scaler,
sampler positions, pending row references, global denominators, accumulated
gradients and metrics, and Python/NumPy/Torch/CUDA random states for every rank.
It binds the data index, model specification, normalization, source and environment.
All ranks agree before the temporary directory is renamed. Existing checkpoints
are never overwritten.

Exact restart requires the same configuration, world size and device type.
Stage transfer requires a completed optimizer boundary. A loaded checkpoint can
perform inference from observable tensors without reopening event files or truth.
These are training checkpoints, distinct from C3's untrained reload artifacts.

## Completed checks

- **162 unique unit tests passed:** 108 existing repository tests and 54 native
  model/runtime tests. The latter include 35 new C4 tests and the 19 C3 tests.
  The optional legacy mass-loss check was not run.
- **Every index reference was checked:** 104,568,278 references over 74,993,223
  selected events. Events can belong to both a reconstruction and classification
  pool, so reference count is larger than event count.
- **All 314 shards passed independent readback:** 942 beginning/middle/end rows,
  covering every input channel and mask, targets, learning weights and identities.
- **Each stage sampled 512 real training events; 64 per stage passed native
  forward/backward checks.** These are software probes with evaluation-mode
  models and no optimizer update. Stage 2/3 retained 128 unknown-count events;
  384 had valid count labels and all 512 had valid W labels.
- **Accumulation agreed with the effective-batch calculation:** the MC loss
  difference was zero and the largest gradient difference was `1.49e-8`.
- **CPU restart was bitwise identical** at an optimizer boundary, during
  accumulation and after the last backward. The two-process Gloo test also
  checked an empty local task, globally unused parameters, synchronized model
  parameters, consistent validation buffers and exact restart.
- **Saved-model inference used observables only.** Corrupt checkpoints, changed
  inputs, protected-split violations and invalid supervision were rejected.

Real validation rows were inspected for data integrity only. No real validation
or test model scores were examined, and no test rows entered the C4 reader.
Optimizer/restart tests use explicitly synthetic data. Their retained artifacts
must not be used as physics-trained checkpoints.

The complete audit/model process peaked at **0.96 GB** on BRUX. Reading the first
mixed 512-event batch took about **86 s**; rereading the same pools after filling
the cache took about **2 s**. These are individual I/O probes, not throughput or
GPU-memory estimates. C5 must measure cold and cached performance on Oscar.

## Commands and next checkpoint

Use the validated C3 environment with this checkout on `PYTHONPATH`. Indexing is
resumable per shard:

```bash
python -m spanet_reco.training index C2_DIRECTORY C4_INDEX_DIRECTORY
```

The stage runner is for an explicitly bounded Oscar pilot. It requires CUDA,
a fresh output directory and an explicit update budget:

```bash
python -m spanet_reco.training train C2_DIRECTORY C4_INDEX_DIRECTORY RUN_DIRECTORY \
  --stage 0 --seed 101 --updates 20
```

Use `--parent CHECKPOINT` for the next stage and `--resume CHECKPOINT` for an
exact continuation in a new run directory. Use `torchrun` for multiple workers.
The runner records updates, periodic source-specific validation and checkpoints.
It does not launch C6 production or select a physics model automatically.

C5 must check GPU/AMP execution and resume, tiny-set overfitting, resource cost,
the provisional sampling mixture, and checkpoint-selection/early-stopping policy.
The C4 CPU optimizer tests use synthetic events. MC bridge checks use training
rows with the model in evaluation mode and make no optimizer updates.

The complete index and probe can be reproduced with
[`check_c4_training.py`](../../scripts/check_c4_training.py):

```bash
python scripts/check_c4_training.py C2_DIRECTORY C4_INDEX_DIRECTORY \
  C3_SPECIFICATION_JSON NEW_VALIDATION_DIRECTORY
```

The BRUX outputs are under this checkout's `outputs/c4-index-20261108-v1`,
`outputs/c4-validation-20261108-v1` and `outputs/c4-validation-20261108-v2`.
The final bridge record reuses the completed full index audit only after
verifying its input identities, index hash and unchanged data/auditor source.
`outputs/c4-development` contains logs, JUnit results and the retained synthetic
two-process fixture. No C5 job has been submitted.
