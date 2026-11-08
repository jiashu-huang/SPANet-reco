#!/usr/bin/env python3
"""Validate untrained native B0 and controls on BRUX. No optimizer updates."""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import itertools
import json
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from spanet.dataset.types import Source
from spanet.network.jet_reconstruction.jet_reconstruction_network import JetReconstructionNetwork
from spanet.options import Options
from torch.nn import functional as F

from spanet_reco.c2.common import content_digest, digest, read_json, write_json
from spanet_reco.grand.artifact import load_model, save_model
from spanet_reco.grand.model import GrandNetwork, paired_controls, transfer_reconstruction
from spanet_reco.grand.observables import read_observables
from spanet_reco.grand.schema import CLASS_COUNTS, specification_from_c2

ATOL, RTOL = 1e-6, 1e-5


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
    return float((actual - expected).abs().max()) if actual.numel() else 0.0


def sources(observables):
    return tuple(observables[name] for name in ("Jets", "Event"))


def state_copy(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def state_hash(model):
    import hashlib

    return content_digest(
        {
            name: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name, value in model.state_dict().items()
        }
    )


def expect_error(function, error=ValueError):
    try:
        function()
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


def prepare_sample(c2, output, spec):
    """Select only certified training rows, with source and jet-count coverage."""
    readback = read_json(c2 / "readback-validation.json")
    original = c2 / "readback/native-compatibility.h5"
    if digest(original) != readback["native_sample"]["sha256"]:
        raise ValueError("C2 readback sample changed")
    files = {row["file_id"]: row for row in read_json(c2 / "manifest.json")["files"]}
    with h5py.File(original) as src:
        file_ids = src["META/file_id"][:]
        training = np.array([files[int(key)]["split"] == "train" for key in file_ids])
        source_ids = src["META/source_id"][:]
        multiplicity = src["INPUTS/Jets/MASK"][:].sum(1)
        matched = src["TARGETS/had_top/MASK"][:]
        counts = src["CLASSIFICATIONS/EVENT/extra_b_bin"][:]
        chosen = set()
        for source in range(3):
            eligible = training & (source_ids == source)
            chosen.update(np.flatnonzero(eligible)[:64].tolist())
            for column, values in (
                (multiplicity, range(4, 11)),
                (matched, (False, True)),
                (counts, (-1, 0, 1, 2, 3, 4)),
            ):
                for value in values:
                    chosen.update(np.flatnonzero(eligible & (column == value))[:2].tolist())
        by_source = [
            [row for row in sorted(chosen) if source_ids[row] == source] for source in range(3)
        ]
        indices = np.array(
            [
                row
                for triple in itertools.zip_longest(*by_source)
                for row in triple
                if row is not None
            ],
            dtype=np.int64,
        )
        assert len(indices) <= 4096 and training[indices].all()
        leaves = []
        src.visititems(
            lambda name, obj: leaves.append(name) if isinstance(obj, h5py.Dataset) else None
        )
        sample = output / "training-software-sample.h5"
        observable_file = output / "observables-only.h5"
        with (
            h5py.File(sample, "w", libver=("v110", "v110")) as dst,
            h5py.File(observable_file, "w", libver=("v110", "v110")) as obs,
        ):
            for name in leaves:
                # The certified 8,328-row source is bounded; this also preserves
                # the interleaved source order without HDF5 fancy-index sorting.
                values = src[name][:][indices]
                dst.create_dataset(name, data=values, compression="gzip")
                if name.startswith("INPUTS/"):
                    obs.create_dataset(name, data=values, compression="gzip")
            dst.attrs["purpose"] = "C3 software validation only; no training"
            obs.attrs["input_format"] = spec["input_format"]
        report = {
            "rows": len(indices),
            "split": "train",
            "optimizer_updates": 0,
            "source_counts": {
                name: int((source_ids[indices] == i).sum())
                for i, name in enumerate(("TT2Q", "TTCB", "TTBB"))
            },
            "jet_multiplicities": sorted(set(multiplicity[indices].tolist())),
            "count_bins_present": sorted(set(counts[indices].tolist())),
            "fully_matched": int(matched[indices].sum()),
            "readback_sha256": digest(original),
            "readback_rows": indices.tolist(),
            "sample_sha256": digest(sample),
            "observables_sha256": digest(observable_file),
            "no_validation_or_test_model_scores": True,
        }
    return sample, observable_file, report


def test_native_parity(spec, sample, output, obs):
    event = output / "event-joint.yaml"
    event.write_text(spec["event_yaml"])
    options = Options()
    vars(options).update(spec["options"])
    options.event_info_file = str(event)
    options.training_file = options.validation_file = str(sample)
    torch.manual_seed(101)
    native = JetReconstructionNetwork(options).eval()
    torch.manual_seed(101)
    wrapper = GrandNetwork(spec).eval()
    own = wrapper.state_dict()
    theirs = native.state_dict()
    assert set(theirs) - set(own) == {"event_permutation_tensor"}
    assert not set(own) - set(theirs)
    assert all(torch.equal(value, theirs[name]) for name, value in own.items())
    assert native.training_dataset.compute_classification_class_counts() == CLASS_COUNTS
    with torch.no_grad():
        expected = native(sources(obs))
        actual = wrapper(sources(obs))
    errors = {}
    for name, value in zip(wrapper.assignment_names, expected.assignments, strict=True):
        errors[name] = close(actual.assignment_log_probabilities[name].exp(), value.exp())
    for name, value in expected.classifications.items():
        errors[name] = close(actual.classification_logits[name], value)
    native_hard = native.predict_assignments(sources(obs))
    wrapped_hard = wrapper.predict_observables(obs)["hard_assignment"]
    native_hard[0][:, 1:3].sort(axis=1)
    for name, indices in zip(wrapper.assignment_names, native_hard, strict=True):
        np.testing.assert_array_equal(indices, wrapped_hard[name])
    return {
        "state_tensors_identical": len(own),
        "maximum_errors": errors,
        "native_hard_decoder_parity": "passed",
    }


def greedy_choice_deficit(log_probabilities, choices, tolerance=2e-6):
    """Require a valid native greedy path, allowing only tied float32 maxima.

    Native argmax breaks ties by array position. Hard indices cannot be strictly
    permutation equivariant at a tie. This checks every greedy decision, not
    merely the total score, and rejects a lower-scoring non-tied alternative.
    """
    arrays = {name: values.detach().cpu().numpy() for name, values in log_probabilities.items()}

    def visit(remaining, row):
        if not remaining:
            return 0.0
        maximum = max(float(value.max()) for value in remaining.values())
        best = float("inf")
        for name, values in remaining.items():
            selected = tuple(choices[name][row])
            deficit = maximum - float(values[selected])
            if not np.isfinite(deficit) or deficit > tolerance:
                continue
            following = {key: value.copy() for key, value in remaining.items() if key != name}
            for value in following.values():
                for axis in range(value.ndim):
                    selector = [slice(None)] * value.ndim
                    selector[axis] = list(selected)
                    value[tuple(selector)] = -np.inf
            best = min(best, max(deficit, visit(following, row)))
        return best

    deficits = [
        visit({name: values[row] for name, values in arrays.items()}, row)
        for row in range(len(next(iter(choices.values()))))
    ]
    if not all(np.isfinite(deficits)):
        raise AssertionError("Hard assignments disagree beyond native greedy score ties")
    return max(deficits)


def test_greedy_tie_audit():
    had = torch.full((1, 4, 4, 4), -9.0)
    had[0, 0, 1, 2] = had[0, 1, 0, 2] = -3.0
    logits = {"had_top": had, "lep_top": torch.tensor([[-10.0, -10.0, -10.0, -0.01]])}
    tied = {"had_top": np.array([[1, 0, 2]]), "lep_top": np.array([[3]])}
    assert greedy_choice_deficit(logits, tied) == 0
    bad = {**tied, "had_top": np.array([[2, 0, 1]])}
    expect_error(lambda: greedy_choice_deficit(logits, bad), AssertionError)
    return {"exact_tie_accepted": True, "non_tied_submaximum_rejected": True}


@torch.no_grad()
def test_probabilities_and_invariance(model, obs):
    model.eval()
    prediction = model.predict_observables(obs)
    output = model(sources(obs))
    had = output.assignment_log_probabilities["had_top"].exp()
    lep = output.assignment_log_probabilities["lep_top"].exp()
    mask = obs["Jets"].mask
    jets = mask.shape[1]
    index = torch.arange(jets)
    distinct = (
        (index[:, None, None] != index[None, :, None])
        & (index[:, None, None] != index[None, None, :])
        & (index[None, :, None] != index[None, None, :])
    )
    valid = (
        mask[:, :, None, None] & mask[:, None, :, None] & mask[:, None, None, :] & distinct[None]
    )
    assert (had[~valid] == 0).all() and (lep[~mask] == 0).all()
    assert torch.isfinite(output.assignment_log_probabilities["had_top"][valid]).all()
    close(had.flatten(1).sum(1), torch.ones(len(mask)))
    close(lep.sum(1), torch.ones(len(mask)))
    symmetry = close(had, had.transpose(2, 3))
    for name, value in prediction["classification_probabilities"].items():
        assert value.shape == (len(mask), CLASS_COUNTS[name])
        assert torch.isfinite(value).all() and (value >= 0).all()
        close(value.sum(1), torch.ones(len(mask)))
    # Moving padding through the collection also tests that padding is not
    # inferred from slot position or from a feature value.
    permutation = torch.tensor([9, 3, 0, 8, 1, 7, 2, 6, 4, 5])
    permuted = {**obs, "Jets": Source(obs["Jets"].data[:, permutation], mask[:, permutation])}
    perm_output = model(sources(permuted))
    permutation_errors = {
        "had_top": close(
            perm_output.assignment_log_probabilities["had_top"].exp(),
            had[:, permutation][:, :, permutation][:, :, :, permutation],
        ),
        "lep_top": close(
            perm_output.assignment_log_probabilities["lep_top"].exp(), lep[:, permutation]
        ),
    }
    for name, value in output.classification_logits.items():
        permutation_errors[name] = close(perm_output.classification_logits[name], value)
    decoded = model.predict_observables(permuted)["hard_assignment"]
    remapped_choices = {}
    changed = {}
    for name, chosen in decoded.items():
        remapped = permutation.numpy()[chosen]
        if name == "had_top":
            remapped[:, 1:3].sort(axis=1)
        remapped_choices[name] = remapped
        changed[name] = int(np.any(remapped != prediction["hard_assignment"][name], axis=1).sum())
    deficit = greedy_choice_deficit(output.assignment_log_probabilities, remapped_choices)
    # Finite nonsense in masked slots must have no effect.
    modified = obs["Jets"].data.clone()
    modified[~mask] = 12345.0
    padded = model(sources({**obs, "Jets": Source(modified, mask)}))
    padding_errors = {}
    for name, value in output.assignment_log_probabilities.items():
        padding_errors[name] = close(padded.assignment_log_probabilities[name].exp(), value.exp())
    for name, value in output.classification_logits.items():
        padding_errors[name] = close(padded.classification_logits[name], value)
    # Removing unused slots changes tensor size, but not the represented event.
    row = int(torch.argmin(mask.sum(1)))
    n = int(mask[row].sum())
    assert 4 <= n < 10
    full = {
        name: Source(data[row : row + 1], mask_[row : row + 1])
        for name, (data, mask_) in obs.items()
    }
    cropped = {**full, "Jets": Source(full["Jets"].data[:, :n], full["Jets"].mask[:, :n])}
    a, b = model(sources(full)), model(sources(cropped))
    close(
        a.assignment_log_probabilities["had_top"][:, :n, :n, :n].exp(),
        b.assignment_log_probabilities["had_top"].exp(),
    )
    close(
        a.assignment_log_probabilities["lep_top"][:, :n].exp(),
        b.assignment_log_probabilities["lep_top"].exp(),
    )
    for name, value in a.classification_logits.items():
        close(value, b.classification_logits[name])
    return {
        "probability_sums": "passed",
        "invalid_assignment_mass": 0,
        "w_symmetry_max_error": symmetry,
        "permutation_max_errors": permutation_errors,
        "padding_max_errors": padding_errors,
        "hard_decode_remapping": "passed up to native float32 score ties",
        "hard_decode_changed_rows": changed,
        "hard_decode_max_greedy_log_score_deficit": deficit,
        "hard_decode_log_score_tie_tolerance": 2e-6,
        "single_event_padding_removed": n,
        "all_distinct_real_jet_candidates_allowed": True,
    }


def probe_loss(output, sample, rows, tasks):
    """Unweighted gradient probe, not the C4 training objective/reduction."""
    losses = []
    with h5py.File(sample) as file:
        if "assignment" in tasks:
            mask = torch.from_numpy(file["TARGETS/had_top/MASK"][:rows])
            assert mask.any()
            for name, roles in (("had_top", ("b", "q1", "q2")), ("lep_top", ("b",))):
                indices = [torch.arange(rows)[mask]] + [
                    torch.from_numpy(file[f"TARGETS/{name}/{role}"][:rows])[mask] for role in roles
                ]
                losses.append(-output.assignment_log_probabilities[name][tuple(indices)].mean())
        if "classification" in tasks:
            for name, value in output.classification_logits.items():
                target = torch.from_numpy(file[f"CLASSIFICATIONS/{name}"][:rows])
                valid = target >= 0
                assert valid.any()
                losses.append(F.cross_entropy(value[valid], target[valid]))
    return torch.stack(losses).sum()


def gradient_groups(model):
    result = {}
    for name, module in (
        ("embedding", model.embedding),
        ("encoder", model.encoder),
        ("branches", model.branch_decoders),
        ("heads", model.classification_decoder),
    ):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert all(torch.isfinite(value).all() for value in grads)
        result[name] = sum(float(value.abs().sum()) for value in grads)
    return result


def test_controls_and_gradients(spec, sample, obs):
    torch.manual_seed(101)
    reconstruction = GrandNetwork(spec, "reconstruction_only")
    assert not reconstruction.classification_decoder.networks
    torch.manual_seed(202)
    joint = GrandNetwork(spec)
    heads = state_copy(joint.classification_decoder)
    transfer_reconstruction(reconstruction, joint)
    assert all(
        torch.equal(value, joint.classification_decoder.state_dict()[name])
        for name, value in heads.items()
    )
    for name in ("embedding", "encoder", "branch_decoders"):
        assert state_hash(getattr(reconstruction, name)) == state_hash(getattr(joint, name))
    rng_before = torch.random.get_rng_state().clone()
    controls = paired_controls(joint)
    assert torch.equal(rng_before, torch.random.get_rng_state())
    for model in controls.values():
        for name, value in model.state_dict().items():
            assert torch.equal(value, joint.state_dict()[name])
    result = {}
    for mode, model in controls.items():
        original = state_copy(model)
        model.train()
        if mode == "frozen_classifier":
            assert not model.encoder.training and not model.embedding.training
            assert model.classification_decoder.training
        tasks = (
            ("assignment", "classification")
            if mode == "joint"
            else (("assignment",) if mode == "reconstruction_only" else ("classification",))
        )
        model.zero_grad(set_to_none=True)
        loss = probe_loss(model(sources(obs)), sample, len(obs["Jets"].data), tasks)
        assert torch.isfinite(loss)
        loss.backward()
        norms = gradient_groups(model)
        assert norms["heads"] > 0 if mode != "reconstruction_only" else norms["heads"] == 0
        assert norms["branches"] > 0 if "assignment" in tasks else norms["branches"] == 0
        for name in ("embedding", "encoder"):
            assert norms[name] == 0 if mode == "frozen_classifier" else norms[name] > 0
        if mode == "frozen_classifier":
            assert all(
                torch.equal(value, model.state_dict()[name])
                for name, value in original.items()
                if not name.startswith("classification_decoder.")
            )
        result[mode] = {"gradient_absolute_sums": norms, "parameters": model.parameter_counts()}
        model.load_state_dict(original)
        model.zero_grad(set_to_none=True)
    # The joint arm's classification gradient must stop before assignment branches.
    joint.zero_grad(set_to_none=True)
    classification_loss = probe_loss(
        joint(sources(obs)), sample, len(obs["Jets"].data), ("classification",)
    )
    classification_loss.backward()
    norms = gradient_groups(joint)
    assert norms["heads"] > 0 and norms["encoder"] > 0 and norms["branches"] == 0
    result["joint_classification_gradient_route"] = norms
    # Likewise, reconstruction must not update event heads.
    joint.zero_grad(set_to_none=True)
    probe_loss(joint(sources(obs)), sample, len(obs["Jets"].data), ("assignment",)).backward()
    norms = gradient_groups(joint)
    assert norms["heads"] == 0 and norms["encoder"] > 0 and norms["branches"] > 0
    result["joint_assignment_gradient_route"] = norms
    return result


def test_artifacts_and_rejections(spec, obs, output, evidence):
    fingerprints = {}
    for seed in (101, 202, 303):
        torch.manual_seed(seed)
        first = GrandNetwork(spec).eval()
        torch.manual_seed(seed)
        with patch("h5py.File", side_effect=AssertionError("Model construction opened event data")):
            second = GrandNetwork(spec).eval()
        assert state_hash(first) == state_hash(second)
        fingerprints[str(seed)] = state_hash(first)
    assert len(set(fingerprints.values())) == 3
    torch.manual_seed(101)
    controls = paired_controls(GrandNetwork(spec))
    records = {}
    for mode, model in controls.items():
        model.eval()
        path = output / "models" / mode
        record = save_model(path, model, seed=101, evidence=evidence)
        expected = model.predict_observables(obs)
        with patch("h5py.File", side_effect=AssertionError("Reload opened event data")):
            restored, restored_record = load_model(path)
            actual = restored.predict_observables(obs)
        assert record == restored_record and actual["model_hash"] == record["model_hash"]
        for kind in ("assignment_log_probabilities", "classification_probabilities"):
            for name, value in expected[kind].items():
                a, b = value, actual[kind][name]
                close(a.exp(), b.exp()) if kind.startswith("assignment") else close(a, b)
        for name, value in expected["hard_assignment"].items():
            np.testing.assert_array_equal(value, actual["hard_assignment"][name])
        expect_error(
            lambda path=path, model=model: save_model(path, model, seed=101, evidence={}),
            FileExistsError,
        )
        records[mode] = record
    model = controls["joint"]
    expect_error(lambda: model.predict_observables({**obs, "GenWDecay": torch.zeros(1)}))
    bad = copy.deepcopy(obs)
    bad["Jets"].mask[:] = False
    expect_error(lambda: model.predict_observables(bad))
    bad = copy.deepcopy(obs)
    bad["Jets"].data[0, 0, 0] = float("nan")
    expect_error(lambda: model.predict_observables(bad))
    bad_spec = copy.deepcopy(spec)
    bad_spec["class_counts"]["EVENT/extra_b_bin"] = 3
    expect_error(lambda: GrandNetwork(bad_spec))
    corrupt = output / "corruption-test"
    shutil.copytree(output / "models/joint", corrupt)
    with (corrupt / "weights.pt").open("ab") as file:
        file.write(b"corruption-check")
    expect_error(lambda: load_model(corrupt))
    shutil.rmtree(corrupt)
    return {
        "seeds": fingerprints,
        "artifacts": records,
        "no_event_file_on_construct_reload_infer": True,
        "truth_metadata_invalid_inputs_wrong_vocabulary_corruption_rejected": True,
    }


def benchmark(spec, sample, obs):
    records = {}
    torch.manual_seed(101)
    controls = paired_controls(GrandNetwork(spec))
    for mode, model in controls.items():
        model.eval()
        with torch.no_grad():
            model(sources(obs))
            times = []
            for _ in range(3):
                start = time.perf_counter()
                model(sources(obs))
                times.append(time.perf_counter() - start)
        tasks = (
            ("assignment", "classification")
            if mode == "joint"
            else (("assignment",) if mode == "reconstruction_only" else ("classification",))
        )
        model.train()
        backwards = []
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            start = time.perf_counter()
            probe_loss(model(sources(obs)), sample, len(obs["Jets"].data), tasks).backward()
            backwards.append(time.perf_counter() - start)
        records[mode] = {
            "batch": len(obs["Jets"].data),
            "forward_seconds_median": float(np.median(times)),
            "forward_backward_probe_seconds_median": float(np.median(backwards)),
            "backward_includes_small_hdf5_target_read": True,
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "repetitions": 3,
            "optimizer_updates": 0,
        }
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {
        "checkpoint": "C3",
        "state": "running",
        "training_started": False,
        "optimizer_updates": 0,
        "checks": {},
        "failures": [],
    }
    report = args.output / "validation.json"
    try:
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
        assert importlib.metadata.version("rich") == "13.9.4"
        spec = specification_from_c2(
            args.c2, root / "configs/grand-network/b0-native-joint.options.json"
        )
        write_json(args.output / "specification.json", spec)
        sample, observable_file, sample_report = prepare_sample(args.c2, args.output, spec)
        result["sample"] = sample_report
        obs = read_observables(observable_file, spec, start=0, stop=min(64, sample_report["rows"]))
        all_obs = read_observables(observable_file, spec, start=0, stop=sample_report["rows"])
        checks = result["checks"]
        checks["greedy_tie_audit_regression"] = test_greedy_tie_audit()
        checks["native_parity"] = test_native_parity(spec, sample, args.output, all_obs)
        print("Native state/forward parity passed", flush=True)
        torch.manual_seed(101)
        checks["invariance"] = test_probabilities_and_invariance(GrandNetwork(spec).eval(), all_obs)
        print("Probabilities, W symmetry, permutation and padding checks passed", flush=True)
        checks["controls_and_gradients"] = test_controls_and_gradients(spec, sample, obs)
        print("Control isolation and finite gradient routes passed", flush=True)
        evidence = {
            "c2": spec["provenance"],
            "checker_sha256": digest(__file__),
            "specification_sha256": digest(args.output / "specification.json"),
        }
        checks["artifacts_and_rejections"] = test_artifacts_and_rejections(
            spec, all_obs, args.output, evidence
        )
        result["resources"] = benchmark(spec, sample, obs)
        result["environment"] = {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in (
                    "torch",
                    "pytorch-lightning",
                    "numpy",
                    "h5py",
                    "numba",
                    "PyYAML",
                    "rich",
                    "spanet",
                )
            },
            "torch_cuda_build": torch.version.cuda,
            "gpu_execution_tested": False,
        }
        result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        result["memory_scope"] = (
            "Peak of full CPU check process, including native reference and multiple models; not GPU memory"
        )
        result["code"] = {
            "files": {
                str(path.relative_to(root)): digest(path)
                for path in [Path(__file__), *sorted((root / "src/spanet_reco/grand").glob("*.py"))]
            }
        }
        result["state"] = "passed"
        result["next_checkpoint"] = "C4: training loader and independent weighted loss integration"
    except Exception as error:
        result["state"] = "failed"
        result["failures"].append({"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        write_json(report, result)
    print(
        json.dumps(
            {
                "state": result["state"],
                "report": str(report),
                "sample_events": result["sample"]["rows"],
                "optimizer_updates": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
