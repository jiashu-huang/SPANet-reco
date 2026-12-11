# SPANet-reco

Event reconstruction and event selection for the Vcb analysis with SPANet, in
semileptonic ttbar MC: signal TTtoLNuCB (W to cb), and backgrounds TTtoLNu2Q and
TTBB. The goal is to find the two jets of the hadronic W, as an unordered pair,
and to select W to cb events. In a selected event the jet with the highest b
score is taken as the W's b jet, and its partner in the W pair is the charm
candidate.

## Status

2026-12-11

**The current approach has two stages.** Both are implemented, tested and
trained on Oscar.

| Stage | What it does | Plan | Code |
| --- | --- | --- | --- |
| 1 | A SPANet that learns the jet assignment only. It trains on fake TTCB (TT2Q events in which the jet of the W's down-type quark is given a drawn b score) and is judged on real TTCB. | [docs/stage1/PLAN.md](docs/stage1/PLAN.md) | `src/spanet_reco/stage1/` |
| 2 | A second network that runs on the events passing the stage-1 selection and says which kind of event it is: TTCB, TT2Q or TTBB. It is compared with a boosted-tree baseline. | [docs/stage2/PLAN.md](docs/stage2/PLAN.md) | `src/spanet_reco/stage2/` |

Per jet, both stages see the kinematics and the raw UParT b score, and stage 2
also sees stage 1's answer. The PNet b score, the charm tags, the charge inputs
and the lepton charge are hidden from both. A fake b jet's other tagger outputs
are still those of a light jet, so they are not written to the training files.

Six stage-1 runs (fake TTCB version 1 and version 2, three seeds each) and six
stage-2 runs (three seeds, two folds each) have been trained. Run folders and
checkpoints are under `outputs/`, which Git ignores. The scripts that made the
stage-2 sample, the boosted-tree baseline and the comparison of the two live
there too and are tracked by name; [outputs/README.md](outputs/README.md) gives
the order in which they run.

**The Grand Network is retired.** The joint model of C0 to C6, which
reconstructed and classified events in one network, is no longer pursued. Its
code is still in use: stage 1 trains the Grand Network's reconstruction part
with the same input schema (`grand`), dataset code (`c2`) and training engine
(`training`), and stage 2 uses the same dataset helpers and encoder settings.
The C5 pilot and C6 campaign code (`pilot`, `production`) and the documents in
`docs/grand-network/` are kept as a record. The two status notes below are
historical, and the Pipeline and Model sections further down describe the
September seven-jet model.

### Grand Network, as of 2026-11-09

**The Grand Network's C6 campaign has started on Oscar.** Three seeds are submitted
for fresh TT2Q/TTBB pretraining, signal adaptation, head warmup and four paired
comparison arms. The [C6 plan](docs/grand-network/c6-production.md) fixes budgets
and validation selection, with resumable Slurm jobs and the corrected sampler.
All 38 relevant software checks passed. Full training and physics results remain
pending; see the [launch record](docs/grand-network/c6-validation-2026-11-09.json).

The [C5 pilot](docs/grand-network/c5-pilot.md) previously passed tiny-set learning,
all training stages, paired controls, and GPU restart/inference checks. The
[sampling correction](docs/grand-network/sampling-v2.md) retains unknown-count
backgrounds at their observed background frequency and removes excessive reuse.

The [C2 dataset](docs/grand-network/c2-dataset.md) is complete: the 2024
TT2Q/TTCB/TTBB dataset retains 82,734,098 events in protected splits, including
32,626,960 events with full reconstruction truth. Full integrity, source readback
and native SPANet loading passed.

### Seven-jet SPANet, as of 2026-09-23

- The September 8 Summer24 MC is extracted and built into training, validation,
  and test files (`data/datasets/mc20260908-v1`, not in Git); see
  [README-extraction.md](README-extraction.md).
- The SPANet event definition, options, and an optional hadronic top and W mass
  chi-square loss are in place and tested on CPU.
- A Slurm job trains on one GPU of Brown's Oscar cluster.
- Next: full-data training on Oscar, comparing plain SPANet with the mass
  chi-square loss over several seeds, and evaluation on the test split.

## Pipeline

| Step | Tool | Where it runs | Guide |
| --- | --- | --- | --- |
| 1. Extract features and truth assignments from processed MC | `nano-spanet-extractor` with [`configs/extract-vcb.yaml`](configs/extract-vcb.yaml), via [`scripts/extract_mc20260908.sh`](scripts/extract_mc20260908.sh) | BRUX | [Running the pipeline](docs/running.md#1-extract-features-brux) |
| 2. Build training, validation, and test files | `python -m spanet_reco.build_dataset` | BRUX | [Running the pipeline](docs/running.md#2-build-training-validation-and-test-files-brux) |
| 3. Train | [`scripts/slurm_oscar.sh`](scripts/slurm_oscar.sh) or [`scripts/train.sh`](scripts/train.sh), which run `python -m spanet_reco.train` | GPU node | [Running the pipeline](docs/running.md#4-train) |
| 4. Compare runs | [`scripts/compare_checkpoints.py`](scripts/compare_checkpoints.py) | anywhere with SPANet | [Running the pipeline](docs/running.md#after-training) |

## Model

| Object | Selection | Features |
| --- | --- | --- |
| Jets | Up to seven jets with corrected pT > 25 GeV and abs(eta) < 2.4 (AN-25-214), ordered by decreasing pT | Mass, transverse momentum, eta, sin(phi), cos(phi) |
| Jets ranked by b-tag score | Up to three retained jets with the highest available PNet B-tag scores | PNet B-tag score and the same jet's ParTPosvsNeg charge score (fillers 0 and 0.5 on other jets), and a 0/1 `tag_selected` indicator |
| Lepton | Trigger lepton | Transverse momentum, eta, sin(phi), cos(phi), charge |
| MET | Event MET | Magnitude, sin(phi), cos(phi) |

SPANet assigns jets to `had_top` (b, q1, q2), with q1 and q2 interchangeable, and
to `lep_top` (b). Training uses fully matched events only. The loss is SPANet's
cross-entropy of the true assignment, optionally combined with a hadronic top and
W mass chi-square: `alpha * L_SPANet + (1 - alpha) * <chi2>`.

## Documentation

| Document | Contents |
| --- | --- |
| [Stage 1 plan](docs/stage1/PLAN.md) | Assignment-only training on fake TTCB: runs, sets, inputs, targets and what to report |
| [Stage 2 plan](docs/stage2/PLAN.md) | The TTCB / TT2Q / TTBB classifier after stage 1: events, inputs, model, split, training and what to report |
| [README-extraction.md](README-extraction.md) | How the September dataset was made, with event counts |
| [docs/running.md](docs/running.md) | Commands for every step, including the transfer to Oscar and Slurm |
| [docs/oscar.md](docs/oscar.md) | Command-line route on Oscar: setup, transfer, submission, monitoring, results, and comparison |
| [docs/features.md](docs/features.md) | Choosing training features: the extraction mapping and the SPANet event file |
| [docs/spanet-config.md](docs/spanet-config.md) | Event and options files, the mass chi-square loss, and its test runs |
| [docs/custom-loss.md](docs/custom-loss.md) | How to add a physics term to the training loss |
| [docs/input-contract.md](docs/input-contract.md) | Input branches, jet selection, tag scores, and event rejection |
| [docs/target-contract.md](docs/target-contract.md) | Assignment targets, symmetry, fully matched baseline, and evaluation |
| [docs/development-fixture.md](docs/development-fixture.md) | The 200-event development fixture and early checks |
| [Grand network: C0](docs/grand-network/c0-specification.md) | 2024 joint-model contract, native SPANet first baseline, two truth labels, fresh TTBB/TTtoLNu2Q pretraining and acceptance criteria |
| [B0: native joint SPANet](docs/grand-network/b0-native-joint.md) | First-baseline architecture, output/options fragments, dataset interface and implementation checkpoints; candidate-summary extension deferred |
| [C2: common B0 dataset](docs/grand-network/c2-dataset.md) | Five count bins, ten-jet inputs, protected splits, masks, train-only scaling and BRUX conversion |
| [C3: native model and controls](docs/grand-network/c3-model.md) | Implemented B0, three controls, fixed vocabulary, truth-free model interface, validated environment and model checks |
| [C4: data and training integration](docs/grand-network/c4-training.md) | Bounded physical loading, stage sampling, independent weighted losses, distributed metrics and exact CPU restart |
| [C5: Oscar training pilot](docs/grand-network/c5-pilot.md) | Fixed tiny/validation samples, bounded stage experiments, GPU/AMP/NCCL checks and resource measurements |
| [Sampling correction after C5](docs/grand-network/sampling-v2.md) | Current stage-2/3 mixture, rare unknown-count retention, exact integer allocation and versioned restart |
| [C6: full training and comparisons](docs/grand-network/c6-production.md) | Frozen budgets and selection, three paired seeds, durable Slurm continuation, validation predictions and run ledger |

## Repository layout

| Path | Contents |
| --- | --- |
| `configs/` | Extraction mapping, SPANet event file, and SPANet options |
| `src/spanet_reco/` | September model: target reading (`root_io`, `targets`), dataset build (`build_dataset`, `features`), and training (`model`, `train`) |
| `src/spanet_reco/stage1/`, `stage2/` | The two stages: converters, data, models, and the training and evaluation commands |
| `src/spanet_reco/c2/`, `grand/`, `training/` | C2 dataset code, Grand Network schema and model, and the training engine; used by the two stages |
| `src/spanet_reco/pilot/`, `production/` | C5 pilot and C6 campaign of the retired Grand Network |
| `scripts/` | Extraction, training, Slurm, comparison, and fixture preparation |
| `tests/` | Tests with synthetic ROOT and HDF5 files; `spanet_model_checks.py` needs SPANet |
| `environment.yml`, `environment-spanet-gpu.yml` | Development environment, and the SPANet training environment for a GPU node |
| `data/`, `outputs/` | Local datasets and training runs, ignored by Git |

## Development setup

Requires `micromamba`. Run all commands from the repository root. Create the
Python 3.11 environment once, then install the package in editable mode with its
development tools:

```bash
micromamba create -f environment.yml
micromamba run -n spanet-reco python -m pip install -e ".[dev]"
```

Rerun the installation after changing dependencies or package metadata. ROOT
reading uses Uproot and HDF5 access uses h5py; the `dev` extra adds pytest,
Ruff, and PyYAML. SPANet and PyTorch run in a separate environment: locally
`external/SPANet/environment`, and on a GPU node the one from
`environment-spanet-gpu.yml`. The training code runs there from this checkout,
without installation.

Check the environment:

```bash
micromamba run -n spanet-reco python -m pip check
micromamba run -n spanet-reco python -c "import spanet_reco; print(spanet_reco.__file__)"
```

### Check code quality

Run these checks before committing Python changes:

```bash
micromamba run -n spanet-reco python -m pytest tests -q
micromamba run -n spanet-reco ruff check src tests scripts
micromamba run -n spanet-reco ruff format --check src tests scripts
```

Tests use small synthetic ROOT and HDF5 files and need no private MC. The model
checks need SPANet and are skipped unless `SPANET_PYTHON` names its Python:

```bash
SPANET_PYTHON=/isilon/export/home/jhuan166/Vcb/external/SPANet/environment/bin/python \
  micromamba run -n spanet-reco python -m pytest tests -q
```

To apply formatting, run `micromamba run -n spanet-reco ruff format src tests scripts`
and review the changes with `git diff`.

## Development fixture

The [fixture guide](docs/development-fixture.md) describes 100 signal and 100
background events recovered from the pilot study in `spanet-test`, stored under
`data/fixtures/pilot-v1/`. Check their upstream assignments with:

```bash
micromamba run -n spanet-reco python -m spanet_reco.root_io data/fixtures/pilot-v1/signal.root
```

Each file should report 100 events, all fully matched before the extractor's
jet cuts. The fixture is for development only.

## Open decisions

- The weight `alpha` of the mass chi-square loss, and whether to select
  checkpoints by per-sample full-assignment accuracy instead of SPANet's jet
  accuracy.
- Evaluation on the test split, reported separately for each sample, including
  the fraction of events that are fully matched.
- Event weights (none are used now).
