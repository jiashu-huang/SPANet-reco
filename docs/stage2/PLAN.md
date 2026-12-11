# Stage 2 training plan: a TTCB / TT2Q / TTBB classifier after stage 1

Decided 2026-11-30. Stage 2 is a second network that runs after stage 1. Stage 1 names the
four jets of the event; stage 2 says which kind of event it is. It trains on fake TTCB
version 2 against TT2Q and TTBB and is judged on real TTCB. The question is whether it leaves
less background than the boosted-tree baseline of 2026-11-30 at the same signal.

## Events

An event passes stage 1 when one jet has strictly the highest valid UParT b score of the
event, retained and overflow jets together, and that score is above XXT (0.9739). No other cut
is applied. Stage 1 is the version 2 network, seed 101, batch 29,000. Its assignment is taken
with the top-scoring jet forced into the W pair: that jet is called the W's b jet and the
other jet of the pair is the charm candidate.

| Kind | Source file | Events | Expected at 109.82 fb-1 | Role |
| --- | --- | --- | --- | --- |
| Fake TTCB version 2, training files | `fake-v2-train.h5` | 5,030,565 | | trains the TTCB output |
| Fake TTCB version 2, held-out files | `fake-holdout.h5` | 265,674 | | scored only |
| Real target TTCB (the top-scoring jet is the W's b jet) | `TTCB.h5` | 243,359 | 1,019 | scored only: sets the working points |
| Other real TTCB | `TTCB.h5` | 675,014 | 2,830 | scored only: a background |
| TT2Q, at most 2 b-hadron jets | `TT2Q.h5` | 2,151,586 | 4,092,708 | trains the TT2Q output |
| TT2Q, 3 or more b-hadron jets | `TT2Q.h5` | 51,245 | 97,134 | scored only: an overlap with TTBB |
| TTBB | `TTBB.h5` | 1,593,769 | 219,840 | trains the TTBB output |

Real TTCB is never used for training or for choosing a checkpoint. TT2Q is every 9th file of
its sample and TTBB every 3rd, as in the baseline.

### Correction on 2026-12-11: the luminosity is 109.82 fb-1, not 124

The expected events are sums of `finalWeight`, scaled up from the files read to the whole
selected sample and by nothing else. The skims are those of the C1 campaign of 2026-11-04,
and the processor has normalised 2024 MC to 109.82 fb-1 since 2026-09-12. Until this
correction the column above and the `combine` printout said 124 fb-1. Only the label was
wrong; no number in this plan changed. The stage-2 sample keeps the old name in its files
(`expected_at_124fb` in `summary.json`, written by
`outputs/stage2-sample-20261130/summarize.py`), and the figures made from it carry it too.

## Outputs

Three: TTCB, TT2Q, TTBB. The fourth output of the 2026-11-19 outline, Other, has no sample yet
and is not built.

## Inputs

Per jet, on up to ten jets: `log1p_pt`, `log1p_mass`, `eta`, `sin_phi`, `cos_phi` and the raw
UParT b score, as stage 1 saw them (frozen C2 normalisation `c2-b0-20261107-v3`); whether the
score is valid; and four flags that give the jet's role in stage 1's assignment (W's b jet,
charm candidate, b jet of the hadronic top, b jet of the leptonic top).

Per event: the fourteen stage-1 event inputs (lepton, MET, jet count, HT, overflow summary)
and whether the overflow score is valid; the masses of the W pair and of the hadronic top
built from stage 1's assignment (`log1p`); stage 1's four log-probabilities (hadronic and
leptonic top, free and with the top-scoring jet forced into the W pair, clipped at -20); the
logit of stage 1's probability that the top-scoring jet is in the W pair; and whether its free
answer has that jet in the W pair. The masses, log-probabilities and the logit are
standardised with the three training classes counted equally; the statistics are in
`manifest.json`.

Hidden, as in stage 1: PNet b, UParT CvL and CvB, the nine charge inputs and the lepton
charge. They are not in the files.

## Model

SPANet's own embedding and encoder with the Grand Network settings
(`configs/grand-network/b0-native-joint.options.json`: hidden size 64, three encoder layers,
four attention heads, dropout 0.1), and one three-way event output. No assignment branch.
470,339 parameters. The network is trained from scratch; it does not load stage-1 weights.

## Split

Per source, the files are ranked by file index. `fold = rank % 2` halves them. A run trains on
one half and scores the other half, so with the two runs of a seed every event has a score from
a network that did not see its file. These are the halves of the boosted-tree baseline.

Inside a half, every tenth file (`(rank // 2) % 10 == 0`) is the validation part: it is not
trained on and chooses the checkpoint.

## Training

| Setting | Value |
| --- | --- |
| Runs | six: seeds 101, 202, 303, each with fold 0 and fold 1 |
| Batches | 30,000 per run, no early stopping |
| Batch | 510 events: 170 of each class |
| Sampling | inside a class, every training event once per pass, in a new seeded order each pass |
| Loss | cross-entropy; inside a class the weighted mean over the batch, then the mean of the three classes |
| Weights | fake TTCB: \|finalWeight\| x `FakeTTCB_Chance`; TT2Q and TTBB: \|finalWeight\| |
| Optimiser | AdamW, learning rate 3e-4, weight decay 2e-4, gradient clip 1.0 |
| Precision | float32 for training, evaluation and scoring (training was planned in float16 autocast; changed 2026-12-01, see below) |
| Evaluation | every 1,000 batches, on the validation part of the training half |
| Checkpoint | weights saved at every evaluation; the lowest validation loss is chosen, the earliest on a tie |

30,000 batches are about 2.3 passes over the fake TTCB of a half, 5.3 over its TT2Q and 7.0
over its TTBB.

### Change on 2026-12-01: training in float32

The plan was float16 autocast on the GPU. On Oscar the first batch of fold 0 (seed 101) has a
finite loss and a float16 gradient that is not finite, so its update is skipped: 199 of 200
updates in the smoke test, 599 of 600 in the restart check. The same 600 batches in float32
have no skipped batch and take the same time (200 batches and one evaluation in 12 s on an
L40S). The six runs therefore train with `--precision float32` (the user's choice,
2026-12-01). The copies of this file in the handover folder and in the code archive are the
version that was transferred and still say float16.

## What to report

One number per event, as in the baseline:

    D = log p(TTCB) - log(0.949 p(TT2Q) + 0.051 p(TTBB))

with the expected shares of TT2Q (at most 2 b-hadron jets) and TTBB after the selection. The
working points are the cuts on D that keep 2, 5, 10, 15, 20, 25, 30 and 50% of the real target
TTCB. At each: the expected events of the target, TT2Q, TTBB and other TTCB, and the
background per target event. TT2Q with 3 or more b-hadron jets is listed and left out of the
background sum. Also the share of the real target kept at the cuts that keep 10, 30, 50, 70
and 90% of the fake hold-out, separately for target events with all four jets matched and with
a jet missing.

`python -m spanet_reco.stage2 combine DATA RUN_FOLD_0 RUN_FOLD_1` writes this table for one
seed. The baseline to compare with (`baseline-reference.json`), at target kept 5 / 10 / 20 /
25%: 3.96 / 7.47 / 21.64 / 33.38 background events per target event.

## Slurm

One L40S GPU per run, settings as in stage 1: partition `l40s-gcondo`, QOS
`lgouskos-l40s-gcondo`, 4 CPUs, 16 GB. A job stops cleanly after `--max-seconds` or on Slurm's
USR1 warning and prints `PAUSED`; the same command submitted again continues from the last
checkpoint. The exact commands are in `HANDOVER.md`.
