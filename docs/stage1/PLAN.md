# Stage 1 training plan: fake TTCB version 1 against version 2

Decided 2026-11-15. Stage 1 is a SPANet that learns the jet assignment only. It
trains on fake TTCB and is judged on real TTCB. The question is which fake TTCB
version gives the better assignment on real biased TTCB.

## Runs

Six runs: fake TTCB version 1 and version 2, each with seeds 101, 202 and 303.

| Setting | Value |
| --- | --- |
| Batches | 30,000 per run, no early stopping |
| Batch | 512 events, accumulated from 8 microbatches of 64 |
| Evaluation | every 1,000 batches, on the fake hold-out and on real biased TTCB |
| Checkpoint | saved at every evaluation |
| Model | Grand Network, reconstruction only (C6 stage 0): 1,574,488 parameters |
| Optimiser | AdamW, learning rate 3e-4, weight decay 2e-4, gradient clip 1.0 |
| Precision | float16 autocast on the GPU for training, float32 for evaluation |
| Sampling | every training event once per pass, in a new seeded order each pass |

The event weight enters the loss only: each batch's loss is the weighted mean
over its events. Sampling is uniform.

## Sets

| Set | Role | Events kept | Raw weight |
| --- | --- | --- | --- |
| `fake-v1-train` | training, version 1 | events with `FakeTTCB_Biased` | \|finalWeight\| |
| `fake-v2-train` | training, version 2 | all events | \|finalWeight\| x `FakeTTCB_Chance` |
| `fake-holdout` | evaluation, checkpoint choice | all events of the held-out files, version 2 form | \|finalWeight\| x `FakeTTCB_Chance` |
| `real-ttcb-biased` | evaluation, the reported result | fully matched and biased real TTCB | \|finalWeight\| |

Each set's stored weight is its raw weight divided by the set's mean raw weight.

- Hold-out: fake source files sorted by id; every 20th file (position % 20 == 0)
  is held out, the same files in both versions.
- Real TTCB: the TTCB files that C2 sets aside for training, sorted by id; the
  odd positions. This is the validation half of the fake TTCB trial. The even
  positions gave the template's donor jets and are never used for evaluation.
- C2's validation and test files are not opened.
- Biased: the W's b jet has strictly the highest valid UParT b score of all jets
  in the event, retained and overflow, and the score is above 0.9739. A tie is
  not biased.

## Inputs

Jet inputs, on every jet: `log1p_pt`, `log1p_mass`, `eta`, `sin_phi`, `cos_phi`
and the raw UParT b score (`UParTB`).

Event inputs: lepton `log1p_pt`, `eta`, `sin_phi`, `cos_phi`, `is_electron`,
`is_muon`; MET `log1p_pt`, `sin_phi`, `cos_phi`; `n_selected_jets`,
`selected_HT`, `n_overflow`, `overflow_sum_pt`, `overflow_max_valid_UParTB`.

Hidden: PNet b, UParT CvL and CvB, the nine charge inputs and the lepton charge.
The fake b jet's other tagger outputs still belong to a light jet, so they are
not written to the files. The network keeps the Grand Network layout (18 jet and
15 event features, each with a validity bit) and receives every hidden feature
as value 0 with validity 0. A stage-1 checkpoint therefore loads into the Grand
Network unchanged.

All inputs use the frozen C2 normalisation (`c2-b0-20261107-v3`).

## Targets

The full ttbar assignment: the hadronic top (its b jet and an unordered W pair)
and the leptonic top's b jet.

## What to report

For each run, choose the checkpoint with the highest weighted full-assignment
accuracy on the fake hold-out (the earliest on a tie). At that checkpoint report,
on real biased TTCB:

- W-pair accuracy: both W jets found, in either order.
- Full-assignment accuracy: W pair, hadronic top b jet and leptonic top b jet.

`python -m spanet_reco.stage1 summarize RUN` writes both, weighted and
unweighted, to `RUN/summary.json`, together with the last checkpoint's values.
Compare version 1 with version 2 over the three seeds.

## Slurm

One L40S GPU per run, settings as in C6: partition `l40s-gcondo`, QOS
`lgouskos-l40s-gcondo`, 4 CPUs, 16 GB, 4-hour jobs with a USR1 warning 10 minutes
before the limit. A job stops cleanly after 12,600 s or on the warning and prints
`PAUSED`; the same command submitted again continues from the last checkpoint.
The exact commands are in `HANDOVER.md`.
