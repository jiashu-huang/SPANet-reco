"""Stage 1 (jet assignment only, trained on fake TTCB): inputs, sets, weights and split.

Stage 1 keeps the Grand Network input layout (18 jet and 15 event features, each
with a validity bit) so that its model, loss, optimiser and checkpoints are the
unmodified Grand Network ones. Only the features listed here are *shown*. Every
other feature is not written to the stage-1 files at all, and the reader gives
it to the network as value 0 with validity 0, the encoding C2 uses for a missing
measurement. This matters for fake TTCB: the fake b jet's other tagger outputs
still belong to a light jet.

This module needs numpy only, so the converter can run without torch.
"""

from __future__ import annotations

from pathlib import Path

FORMAT = "stage1-fake-ttcb-v1"
DATASETS = Path("/isilon/export/home/jhuan166/Vcb/SPANet-reco/data/datasets")
C2_DIR = DATASETS / "c2-b0-20261107-v3"
FAKE = {"v1": DATASETS / "fake-ttcb-20261113-v1", "v2": DATASETS / "fake-ttcb-20261114-v2"}
MAX_JETS = 10

# Jet inputs: kinematics as in B0 and the raw UParT b score, on every jet.
SHOWN_JET = ("log1p_pt", "log1p_mass", "eta", "sin_phi", "cos_phi", "UParTB")
# Event inputs: lepton and MET kinematics, lepton flavour, jet-count and overflow variables.
SHOWN_EVENT = (
    "lepton_log1p_pt",
    "lepton_eta",
    "lepton_sin_phi",
    "lepton_cos_phi",
    "lepton_is_electron",
    "lepton_is_muon",
    "MET_log1p_pt",
    "MET_sin_phi",
    "MET_cos_phi",
    "n_selected_jets",
    "selected_HT",
    "n_overflow",
    "overflow_sum_pt",
    "overflow_max_valid_UParTB",
)
HIDDEN_JET = (
    "PNetB",
    "ParTPosvsNeg",
    "UParTCvL",
    "UParTCvB",
    "ParTPositive",
    "ParTNegative",
    "ParTZero",
    "Qk05",
    "Qk10",
    "lepton_charge_times_Qk05",
    "lepton_charge_times_Qk10",
    "lepton_charge_times_ParTPositiveMinusNegative",
)
HIDDEN_EVENT = ("lepton_charge",)

# Raw assignment order, as in C2: hadronic top b, W down-type, W up-type, leptonic top b.
ASSIGNMENTS = ("GenHadBJetIdx", "GenHadQ1JetIdx", "GenHadQ2JetIdx", "GenLepBJetIdx")

# One fake source file in twenty is held out, the same files in both versions.
HOLDOUT_EVERY = 20

# name -> source, which files, which events, raw weight before normalisation to mean 1
SETS = {
    "fake-v1-train": {
        "source": "v1",
        "holdout": False,
        "events": "FakeTTCB_Biased",
        "weight": "abs(finalWeight)",
        "role": "train",
    },
    "fake-v2-train": {
        "source": "v2",
        "holdout": False,
        "events": "all",
        "weight": "abs(finalWeight) * FakeTTCB_Chance",
        "role": "train",
    },
    "fake-holdout": {
        "source": "v2",
        "holdout": True,
        "events": "all",
        "weight": "abs(finalWeight) * FakeTTCB_Chance",
        "role": "validation",
    },
    "real-ttcb-biased": {
        "source": "TTCB",
        "holdout": None,
        "events": "fully matched (b-hadron rule) and biased with the real scores; ties not biased",
        "weight": "abs(finalWeight)",
        "role": "validation",
    },
}
TRAIN_SET = {"v1": "fake-v1-train", "v2": "fake-v2-train"}
EVALUATION_SETS = ("fake-holdout", "real-ttcb-biased")


def check_contract(contract: dict) -> None:
    """The shown and hidden lists must partition the frozen C2 feature lists exactly."""
    if contract["max_jets"] != MAX_JETS:
        raise ValueError("Unexpected jet cap")
    for shown, hidden, key in (
        (SHOWN_JET, HIDDEN_JET, "jet_features"),
        (SHOWN_EVENT, HIDDEN_EVENT, "event_features"),
    ):
        if set(shown) & set(hidden) or sorted(shown + hidden) != sorted(contract[key]):
            raise ValueError(f"Stage-1 feature lists do not partition C2 {key}")


def is_holdout(index: int) -> bool:
    """Hold-out rule on the position of a fake source file in the id-sorted list."""
    return index % HOLDOUT_EVERY == 0
