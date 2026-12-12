# Study scripts under `outputs/`

Each study has a folder `outputs/<study>-<date>/` that holds its scripts beside their
results. Git ignores what is in these folders, except the scripts below, which `.gitignore`
lists by name: the stage-2 training files and the numbers stage 2 is compared with are built
by them. Their results, logs and figures stay out of the repository. To track another script,
add its line to `.gitignore`.

The scripts were first committed exactly as they ran between 2026-11-17 and 2026-12-01
(commit `a57aa4c`); the only change since is the luminosity label in the text and printouts
of `summarize.py` and `compare.py`. Each
`source.json` of the stage-2 sample records the sha256 of `make_sample.py`
(`26b1b60ec3cd2f5ead30f867bbb670e2155c8861e13f279fce995633af9ced06`), so that file must not
be edited; a changed selection or reconstruction belongs in a new study folder.

## The chain that builds the stage-2 inputs

All commands run from the repository root on BRUX. The paths of the datasets are those of
`src/spanet_reco/stage1/layout.py`.

| Step | Script | Environment | Reads | Writes |
| --- | --- | --- | --- | --- |
| 1 | `stage1-background-survival-20261117/extract.py` | `spanet-reco` (uproot) | C2 training files of TTCB, TT2Q, TTBB | `stage1-background-survival-20261117/<sample>/part-*.npz` |
| 2 | `stage2-sample-20261130/make_sample.py` | torch | step 1, the stage-1 handover files, a stage-1 checkpoint | `stage2-sample-20261130/<source>/part-*.npz`, `source.json` |
| 3 | `stage2-sample-20261130/summarize.py` | `spanet-reco` | step 2 | `<source>/labels.npz`, `summary.json` |
| 4 | `python -m spanet_reco.stage2.convert` | `spanet-reco` | steps 2 and 3 | the stage-2 HDF5 files and `manifest.json` |
| 5 | `stage2-baseline-20261130/features.py`, then `baseline.py` | `ttbar` (xgboost) | steps 2 and 3 | `features-*.npz`, `baseline.json`, `scores-*.npz` |
| 6 | `stage2-network-20261130/compare.py` | torch | step 4, the run folders copied back from Oscar | `runs/comparison.json` |

```
# 1. Stage-1 inputs and truth of every selected event. TTCB: the validation half.
#    TT2Q: odd event numbers of every 9th file. TTBB: every 3rd file.
cd outputs/stage1-background-survival-20261117
PYTHONPATH=../../src micromamba run -n spanet-reco python extract.py TTCB TTCB
PYTHONPATH=../../src micromamba run -n spanet-reco python extract.py TT2Q TT2Q --every 9
PYTHONPATH=../../src micromamba run -n spanet-reco python extract.py TTBB TTBB --every 3
cd ../..

# 2. Events that pass the stage-1 selection, with stage 1's free and constrained assignment.
#    The checkpoint is fake TTCB version 2, seed 101, batch 29,000.
TORCH=/isilon/export/home/jhuan166/Vcb/environments/grand-network-c3-20261108/bin/python
PYTHONPATH=src $TORCH outputs/stage2-sample-20261130/make_sample.py \
    outputs/stage1-oscar-20261117/runs/v2-seed-101/batch-00029000 \
    fake-v2-train fake-holdout TTCB TT2Q TTBB

# 3. Kind of every event, expected events, masses and truth flags.
micromamba run -n spanet-reco python outputs/stage2-sample-20261130/summarize.py

# 4. The stage-2 training files.
PYTHONPATH=src micromamba run -n spanet-reco python -m spanet_reco.stage2.convert \
    outputs/stage2-sample-20261130 OUT

# 5. Boosted-tree baseline: the 47 reconstructed quantities, then the trees.
cd outputs/stage2-baseline-20261130
micromamba run -n ttbar python features.py
micromamba run -n ttbar python baseline.py
cd ../..

# 6. The network runs against the trees, per seed and for the average of D over the seeds.
PYTHONPATH=src $TORCH outputs/stage2-network-20261130/compare.py outputs/stage2-network-20261130/runs
```

`baseline-reference.json`, which the stage-2 dataset folder carries and `combine` and
`compare.py` print beside the network's numbers, is a cut of `baseline.json`: the entries
`at_target_kept` and `at_fake_holdout_kept` of its last step (`4 + b scores`) and its
`reference` entry, unchanged.

## Fake TTCB with a jet missing (2026-12-11)

Four more scripts are tracked. They add fake TTCB events that are not fully matched to the
stage-2 sample; `docs/stage2/PLAN.md` says why.

| Step | Script | Environment | Reads | Writes |
| --- | --- | --- | --- | --- |
| A | `fake-ttcb-missing-jet-20261211/produce_missing.py` | `spanet-reco` | C2 training files of TT2Q, the b-score template | `fake-ttcb-missing-jet-20261211/{train,holdout}/part-*.npz`, `produce.json` |
| B | `stage2-sample-20261211/add_missing.py` | torch | step A, the sample of 2026-11-30, the same stage-1 checkpoint | `stage2-sample-20261211/<source>/part-*.npz` (links to the old parts, new parts from 100), `source.json` |
| C | `stage2-sample-20261211/summarize.py` | `spanet-reco` | step B | `<source>/labels.npz`, `summary.json` |
| D | `python -m spanet_reco.stage2.convert --signal w-pair` | `spanet-reco` | steps B and C | the stage-2 HDF5 files and `manifest.json` |
| E | `stage2-network-20261211/fixed_background.py` | torch | step D, run folders | a table of trainings at the same expected background |

```
PYTHONPATH=src micromamba run -n spanet-reco python \
    outputs/fake-ttcb-missing-jet-20261211/produce_missing.py outputs/fake-ttcb-missing-jet-20261211
PYTHONPATH=src $TORCH outputs/stage2-sample-20261211/add_missing.py \
    outputs/stage1-oscar-20261117/runs/v2-seed-101/batch-00029000
micromamba run -n spanet-reco python outputs/stage2-sample-20261211/summarize.py
PYTHONPATH=src micromamba run -n spanet-reco python -m spanet_reco.stage2.convert \
    outputs/stage2-sample-20261211 OUT --signal w-pair
micromamba run -n spanet-reco python scripts/check_stage2_readback.py outputs/stage2-sample-20261211 OUT
```

The trainings of 2026-12-11 ran on Oscar and were submitted with three scripts kept in
`stage2-network-20261211/`, each piped to a login node with `bash -s`. All use the six seeds
and folds of 2026-12-01 and chains of 1-hour jobs.

| Script | Training files | Signal | Batches | Run folders on BRUX |
| --- | --- | --- | --- | --- |
| `submit_long.sh` | `stage2-handover-20261130-v1` | fully matched | 150,000 | `stage2-network-20261211/runs-long` |
| `submit_wpair.sh` | `stage2-handover-20261211-v1` | `w-pair` | 30,000 | `stage2-network-20261211/runs-w-pair` |
| `submit_both.sh` | `stage2-handover-20261211-v1` | `w-pair` | 150,000 | `stage2-network-20261211/runs-w-pair-long` |

Four of the six runs of `submit_both.sh` stopped within a minute on a GPU hardware error of
one node before any batch; `submit_both_retry.sh` submitted them again without that node.

`stage2-network-20261130/compare.py RUNS --data FILES` and `fixed_background.py` then read
the run folders copied back.

`produce_missing.py` imports the draw from the version-2 production script and the template
sampler, which live in the Grand Network C6 worktree
(`outputs/fake-ttcb-production-v2-20261114`, `outputs/wcb-btag-template-20261112`) and are not
in the repository. `produce_missing.py --mode matched --seed 20261114` reproduces version 2.

## Luminosity label

The expected events are sums of `finalWeight` and correspond to 109.82 fb-1. The scripts were
written when the label was 124 fb-1. Their text and printouts now say 109.82. `summarize.py`
still writes the keys `expected_at_124fb` and `expected_selected_at_124fb` to `summary.json`:
the key names are kept so that the existing files and a rerun agree. See
`docs/stage2/PLAN.md`.
