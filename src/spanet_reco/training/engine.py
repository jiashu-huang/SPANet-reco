"""Stage transitions and explicit effective-batch optimization.

Distributed replicas SUM gradients once per optimizer update. This is not a DDP
wrapper: DDP's automatic average must not be applied a second time. BatchNorm
uses local microbatch statistics, as in ordinary DDP; rank-local buffers and RNG
are saved. Changing microbatch/world size changes BN/dropout, not the loss weights.
"""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.distributed as dist

from spanet_reco.c2.common import content_digest
from spanet_reco.grand.model import GrandNetwork, paired_controls, transfer_reconstruction

from .objectives import (
    Metrics,
    active_tasks,
    denominators,
    distributed_sum,
    normalized_loss,
    task_sums,
)
from .sampling import derived_seed


@dataclass(frozen=True)
class RuntimeConfig:
    microbatch: int = 64
    effective_batch: int = 512
    weight_decay: float = 2e-4
    clip_norm: float = 1.0
    precision: str = "float32"

    def validate(self, world_size):
        if (
            not 2 <= self.microbatch <= 4096
            or not 4 <= self.effective_batch <= 4096
            or self.effective_batch % world_size
        ):
            raise ValueError("Invalid microbatch/effective batch/world size")
        local = self.effective_batch // world_size
        if local < 2 or local % self.microbatch == 1:
            raise ValueError("Native BatchNorm requires at least two events per local microbatch")
        if self.precision not in ("float32", "float16"):
            raise ValueError("Supported precision: float32 or CUDA float16")
        if (
            not np.isfinite([self.weight_decay, self.clip_norm]).all()
            or self.weight_decay < 0
            or self.clip_norm <= 0
        ):
            raise ValueError("Invalid optimizer settings")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stage_model(specification, stage, seed, *, previous=None, control="joint"):
    if stage not in (0, 1, 2, 3) or control not in (
        "joint",
        "reconstruction_only",
        "classifier_only",
        "frozen_classifier",
    ):
        raise ValueError("Invalid stage or comparison arm")
    if stage < 3 and control != "joint":
        raise ValueError("Comparison arms fork only after common warmup")
    if (stage == 0) != (previous is None):
        raise ValueError("Fresh stage 0 has no parent; later stages require a parent")
    mode = "reconstruction_only" if stage < 2 else "frozen_classifier" if stage == 2 else "joint"
    with torch.random.fork_rng(devices=[]):
        # Construction is on CPU. Do not reset CUDA RNGs outside this CPU fork.
        torch.random.default_generator.manual_seed(derived_seed(seed, stage, "initialization"))
        model = GrandNetwork(specification, mode)
    if stage == 1:
        if previous.mode != "reconstruction_only":
            raise ValueError("Signal adaptation requires a reconstruction checkpoint")
        model.load_state_dict(previous.state_dict(), strict=True)
    elif stage == 2:
        if previous.mode != "reconstruction_only":
            raise ValueError("Head warmup must follow reconstruction adaptation")
        transfer_reconstruction(previous, model)
    elif stage == 3:
        if previous.mode != "frozen_classifier":
            raise ValueError("Joint comparisons must follow frozen head warmup")
        model.load_state_dict(previous.state_dict(), strict=True)
        model = paired_controls(model)[control]
    return model


def optimizer_for(model, stage, config):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = name.startswith("classification_decoder.")
        rate = 3e-4 if stage in (0, 2) or head else 3e-5
        key = "heads" if head else "reconstruction"
        groups.setdefault(key, {"params": [], "lr": rate, "name": key, "parameter_names": []})
        groups[key]["params"].append(p)
        groups[key]["parameter_names"].append(name)
    if not groups:
        raise ValueError("No trainable parameters")
    optimizer = torch.optim.AdamW(list(groups.values()), weight_decay=config.weight_decay)
    # The C0 schedule uses constant per-stage rates. Preserve an explicit
    # scheduler state so restart/transition behavior is testable and versioned.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    return optimizer, scheduler


def sum_parameter_gradients(parameters):
    """SUM across ranks while preserving globally unused parameters as grad=None."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    present = torch.tensor(
        [p.grad is not None for p in parameters], dtype=torch.int32, device=parameters[0].device
    )
    dist.all_reduce(present, op=dist.ReduceOp.MAX)
    flat = torch.cat(
        [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in parameters]
    )
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    offset = 0
    for i, p in enumerate(parameters):
        p.grad = flat[offset : offset + p.numel()].view_as(p) if present[i] else None
        offset += p.numel()


class Engine:
    def __init__(
        self, model, reader, sampler, stage, seed, config=None, *, device="cpu", parent=None
    ):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.config = config or RuntimeConfig()
        self.config.validate(self.world_size)
        self.device = torch.device(device)
        if self.config.precision == "float16" and self.device.type != "cuda":
            raise ValueError("Float16 runtime requires CUDA; CPU validation uses float32")
        if (
            sampler.stage != stage
            or sampler.seed != seed
            or sampler.effective_batch != self.config.effective_batch
        ):
            raise ValueError("Sampler and runtime stage/seed/batch disagree")
        expected = (
            "reconstruction_only"
            if stage < 2
            else "frozen_classifier"
            if stage == 2
            else model.mode
        )
        if model.mode != expected:
            raise ValueError("Model mode disagrees with training stage")
        self.model = model.to(self.device)
        self.reader, self.sampler, self.stage, self.seed = reader, sampler, stage, seed
        self.parent = parent
        self.tasks = active_tasks(model.mode)
        self.optimizer, self.scheduler = optimizer_for(model, stage, self.config)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.config.precision == "float16")
        self.updates = self.attempts = self.skipped_empty = self.skipped_nonfinite = 0
        self.pending = None
        self.last_report = None
        self.metrics = Metrics(self.tasks)
        signature = content_digest(
            {
                "specification": model.specification,
                "mode": model.mode,
                "stage": stage,
                "seed": seed,
                "config": asdict(self.config),
                "index": sampler.index_hash,
                "sampler": sampler.state_dict(),
            }
        )
        if self.world_size > 1:
            signatures = [None] * self.world_size
            dist.all_gather_object(signatures, signature)
            if len(set(signatures)) != 1:
                raise ValueError("Distributed ranks disagree on the run definition")
            for value in model.state_dict().values():
                dist.broadcast(value, src=0)

    def begin(self):
        if self.pending is not None:
            raise ValueError("Finish the pending effective batch first")
        self.model.artifact_hash = None
        refs = self.sampler.next_batch()
        local = refs[self.rank :: self.world_size]
        den = torch.zeros(len(self.tasks), dtype=torch.float64, device=self.device)
        # No forward graph is retained: first pass only reads masks and weights.
        for start in range(0, len(local), self.config.microbatch):
            batch = self.reader.read(local[start : start + self.config.microbatch], split="train")
            den += denominators(batch, self.tasks).to(self.device)
        den = distributed_sum(den)
        if not torch.isfinite(den).all():
            raise ValueError("Nonfinite effective-batch denominators")
        self.optimizer.zero_grad(set_to_none=True)
        self.metrics = Metrics(self.tasks)
        self.pending = {
            "references": local.tolist(),
            "global_references": refs.tolist(),
            "cursor": 0,
            "denominators": den,
            "empty": not bool((den > 0).any()),
        }
        self.model.train()

    def microstep(self):
        if self.pending is None:
            raise ValueError("No effective batch has begun")
        state = self.pending
        refs = state["references"]
        start = state["cursor"]
        if start >= len(refs):
            raise ValueError("All microbatches are complete")
        stop = min(start + self.config.microbatch, len(refs))
        if not state["empty"]:
            batch = self.reader.read(
                np.asarray(refs[start:stop], dtype=np.uint64), split="train"
            ).to(self.device)
            sources = self.model.validate_observables(batch.inputs)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.config.precision == "float16",
            ):
                outputs = self.model(sources)
            sums = task_sums(outputs, batch, self.tasks)
            loss = normalized_loss(sums, self.tasks, state["denominators"])
            self.scaler.scale(loss).backward()
            self.metrics.update(outputs, batch, sums)
        state["cursor"] = stop

    def finish(self):
        if self.pending is None or self.pending["cursor"] != len(self.pending["references"]):
            raise ValueError("Cannot update before all microbatches finish")
        self.attempts += 1
        if self.pending["empty"]:
            # Do not advance Adam moments, weight decay, scheduler, or BN on a
            # wholly unsupervised effective batch.
            self.skipped_empty += 1
        else:
            parameters = [p for p in self.model.parameters() if p.requires_grad]
            # Each local loss already uses global denominators. Do not apply
            # DDP's averaging, and do not weight-decay globally unused tensors.
            sum_parameter_gradients(parameters)
            self.scaler.unscale_(self.optimizer)
            finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in parameters)
            if not finite and not self.scaler.is_enabled():
                raise ValueError("Nonfinite float32 gradients; update refused")
            if finite:
                torch.nn.utils.clip_grad_norm_(
                    parameters, self.config.clip_norm, error_if_nonfinite=True
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if finite:
                self.updates += 1
                self.scheduler.step()
            else:
                self.skipped_nonfinite += 1
        self.last_report = {
            "stage": self.stage,
            "mode": self.model.mode,
            "updates": self.updates,
            "attempts": self.attempts,
            "skipped_empty": self.skipped_empty,
            "skipped_nonfinite": self.skipped_nonfinite,
            "tasks": self.metrics.report(device=self.device),
            "sampler": self.sampler.state_dict(),
        }
        self.pending = None
        self.optimizer.zero_grad(set_to_none=True)
        return self.last_report

    def update(self):
        if self.pending is None:
            self.begin()
        while self.pending["cursor"] < len(self.pending["references"]):
            self.microstep()
        return self.finish()

    def transition(self, next_stage, *, control="joint"):
        if self.pending is not None or next_stage != self.stage + 1 or next_stage > 3:
            raise ValueError("Transitions require a completed batch and the next stage")
        model = stage_model(
            self.model.specification, next_stage, self.seed, previous=self.model, control=control
        )
        return model

    def state_dict(self):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "sampler": self.sampler.state_dict(),
            "pending": self.pending,
            "gradients": {
                n: None if p.grad is None else p.grad.detach().clone()
                for n, p in self.model.named_parameters()
            },
            "metrics": self.metrics.sums.clone(),
            "updates": self.updates,
            "attempts": self.attempts,
            "skipped_empty": self.skipped_empty,
            "skipped_nonfinite": self.skipped_nonfinite,
            "last_report": self.last_report,
        }

    def load_state_dict(self, state):
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        if self.scaler.is_enabled():
            # GradScaler initializes its device tensors lazily. A checkpoint
            # taken after the last backward may resume directly at unscale_(),
            # without another scale(loss) call to initialize those tensors.
            self.scaler.scale(torch.zeros((), device=self.device))
        self.sampler.load_state_dict(state["sampler"])
        self.pending = copy.deepcopy(state["pending"])
        if self.pending is not None:
            self.pending["denominators"] = self.pending["denominators"].to(self.device)
        if set(state["gradients"]) != dict(self.model.named_parameters()).keys():
            raise ValueError("Checkpoint gradient parameter set changed")
        for name, p in self.model.named_parameters():
            gradient = state["gradients"][name]
            p.grad = None if gradient is None else gradient.to(p.device).clone()
        for name in ("updates", "attempts", "skipped_empty", "skipped_nonfinite", "last_report"):
            setattr(self, name, state[name])
        self.metrics.sums = state["metrics"].cpu().clone()
        self.model.train()
