"""Stage 2 (event classifier run after stage 1): classes, inputs, sets and split.

Stage 2 reads the events that pass stage 1 (one jet has strictly the highest UParT b
score of the event, above XXT) and says which kind of event it is: TTCB, TT2Q or TTBB.
It sees what stage 1 saw, plus stage 1's answer:

    per jet    the six stage-1 inputs (C2 scaling), the validity of the b score, and four
               flags that give the jet's role in stage 1's assignment, taken with the
               top-scoring jet forced into the W pair
    per event  the fourteen stage-1 event inputs, the validity of the overflow b score,
               the W-pair and hadronic-top masses of that assignment, stage 1's
               log-probabilities and its probability that the top-scoring jet is in the W pair

No charge output, charm tag or PNet score is an input, as in stage 1.

This module needs numpy only, so the converter can run without torch.
"""

from __future__ import annotations

import numpy as np

from spanet_reco.stage1.layout import MAX_JETS, SHOWN_EVENT, SHOWN_JET

FORMAT = "stage2-classifier-v1"
CLASSES = ("TTCB", "TT2Q", "TTBB")  # the order of the network's outputs
SOURCES = ("fake-v2-train", "fake-holdout", "TTCB", "TT2Q", "TTBB")
# Kinds of the stage-2 sample (outputs/stage2-sample-20261130/summarize.py).
KINDS = {
    0: "fake TTCB",
    1: "real target TTCB",
    2: "other real TTCB",
    3: "TT2Q, at most 2 b-hadron jets",
    4: "TT2Q, 3 or more b-hadron jets",
    5: "TTBB",
    # Fake TTCB that is not fully matched (outputs/fake-ttcb-missing-jet-20261211). Kind 0 is
    # the fully matched fake TTCB of version 2.
    6: "fake TTCB, a top's b jet missing",  # the W pair has its jets
    7: "fake TTCB, the W's charm jet missing",
}
# Which kinds of fake TTCB train the TTCB output. "matched" is the plan of 2026-11-30.
SIGNALS = {"matched": (0,), "w-pair": (0, 6), "all": (0, 6, 7)}


def train_class(signal: str = "matched") -> dict:
    """(source, kind) -> class it trains. Everything else is scored and never trained on: real
    TTCB, the fake hold-out, TT2Q with 3 or more b-hadron jets (an overlap with TTBB), and the
    kinds of fake TTCB that `signal` leaves out."""
    return {**{("fake-v2-train", kind): 0 for kind in SIGNALS[signal]}, ("TT2Q", 3): 1, ("TTBB", 5): 2}


TRAIN_CLASS = train_class()

ROLES = ("w_b", "w_charm_candidate", "had_top_b", "lep_top_b")
JET_CHANNELS = (*SHOWN_JET, "UParTB_valid", *(f"is_{role}" for role in ROLES))
# Stage 1's answer as event inputs. The first seven are standardised with the statistics in
# the manifest; the last is a flag.
STAGE1_VALUES = (
    "log1p_m_w",
    "log1p_m_top",
    "had_c_logp",
    "lep_c_logp",
    "had_logp",
    "lep_logp",
    "logit_p_top_in_pair",
    "free_has_top_in_pair",
)
STANDARDISED = STAGE1_VALUES[:7]
OVERFLOW_SCORE = "overflow_max_valid_UParTB"  # the only stage-1 event input that can be missing
EVENT_CHANNELS = (*SHOWN_EVENT, f"{OVERFLOW_SCORE}_valid", *STAGE1_VALUES)
LOGP_FLOOR = -20.0  # log-probabilities are clipped here before standardising
P_CLIP = 1e-9  # the probability is clipped to [P_CLIP, 1 - P_CLIP] before the logit

VALIDATION_EVERY = 10  # of each half's files, every 10th is its validation part
SPLIT_RULE = (
    "per source, files ranked by file_index; fold = rank % 2; "
    f"validation part of a fold = (rank // 2) % {VALIDATION_EVERY} == 0"
)

assert len(SHOWN_JET) == 6 and len(SHOWN_EVENT) == 14 and SHOWN_EVENT[-1] == OVERFLOW_SCORE
assert MAX_JETS == 10


def split(file_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fold (0 or 1) and validation flag of every event, from the rank of its file."""
    rank = np.searchsorted(np.unique(file_index), file_index)
    return (rank % 2).astype(np.int8), (rank // 2) % VALIDATION_EVERY == 0


def stage1_values(m_w, m_top, had_c_logp, lep_c_logp, had_logp, lep_logp, p_top_in_pair, free_has_top):
    """The eight stage-1 event inputs before standardising, as float64 columns."""
    p = np.clip(np.asarray(p_top_in_pair, np.float64), P_CLIP, 1 - P_CLIP)
    columns = [
        np.log1p(np.asarray(m_w, np.float64)),
        np.log1p(np.asarray(m_top, np.float64)),
        *(np.clip(np.asarray(v, np.float64), LOGP_FLOOR, 0.0) for v in (had_c_logp, lep_c_logp, had_logp, lep_logp)),
        np.log(p) - np.log1p(-p),
        np.asarray(free_has_top, np.float64),
    ]
    return np.stack(columns, axis=1)
