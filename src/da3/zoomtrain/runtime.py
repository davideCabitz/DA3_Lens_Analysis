"""Training runtime for Kaggle 2x T4 (shared by enhancements #7 and #8).

* `dist_setup()`: torch.distributed (NCCL) when launched by torchrun (WORLD_SIZE > 1), else a single process; the same
  script runs in both. `shard(i)` gives each rank its own group indices (index = step * world + rank).
* `Clock`: wall-clock checkpoints every `ckpt_every_min` minutes and a clean stop at `budget_h` hours, so a Kaggle
  session (12 h, no output kept after) always ends with a saved, resumable state.
* `save_state` / `load_state`: atomic checkpoint of the trainable module, optimizer, scheduler, scaler, step and RNG
  (da3.train_utils), resumable on any number of ranks.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from da3.train_utils import rng_state, save_checkpoint, set_rng_state


@dataclass
class Dist:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    device: torch.device = torch.device("cpu")

    @property
    def main(self) -> bool:
        return self.rank == 0

    @property
    def on(self) -> bool:
        return self.world > 1


def dist_setup(device: str | None = None) -> Dist:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        import torch.distributed as td

        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        td.init_process_group("nccl")
        return Dist(rank=td.get_rank(), world=world, local_rank=local, device=torch.device("cuda", local))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return Dist(device=dev)


def dist_cleanup(d: Dist):
    if d.on:
        import torch.distributed as td

        td.barrier()
        td.destroy_process_group()


def all_mean(d: Dist, x: float) -> float:
    if not d.on:
        return float(x)
    import torch.distributed as td

    t = torch.tensor([float(x)], device=d.device)
    td.all_reduce(t)
    return float(t.item()) / d.world


def any_flag(d: Dist, flag: bool) -> bool:
    """True on every rank if any rank says so (a stop decision every rank must share)."""
    if not d.on:
        return bool(flag)
    import torch.distributed as td

    t = torch.tensor([1.0 if flag else 0.0], device=d.device)
    td.all_reduce(t)
    return bool(t.item() > 0)


class Clock:
    def __init__(self, budget_h: float, ckpt_every_min: float = 30.0, t0: float | None = None):
        self.t0 = time.time() if t0 is None else t0
        self.budget_s = float(budget_h) * 3600.0
        self.every_s = float(ckpt_every_min) * 60.0
        self.last = self.t0

    def elapsed_h(self) -> float:
        return (time.time() - self.t0) / 3600.0

    def checkpoint_due(self) -> bool:
        if time.time() - self.last >= self.every_s:
            self.last = time.time()
            return True
        return False

    def out_of_time(self, margin_s: float = 0.0) -> bool:
        return self.budget_s > 0 and time.time() - self.t0 >= self.budget_s - margin_s


def unwrap(m):
    return m.module if hasattr(m, "module") else m


def save_state(path: Path, module, opt, sched, scaler, step: int, extra: dict | None = None):
    save_checkpoint(Path(path), model=unwrap(module).state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    scaler=scaler.state_dict() if scaler is not None else None, step=int(step), rng=rng_state(),
                    extra=extra or {})


def load_state(path: Path, module, opt=None, sched=None, scaler=None, restore_rng: bool = True) -> dict:
    st = torch.load(path, map_location="cpu", weights_only=False)
    unwrap(module).load_state_dict(st["model"])
    if opt is not None:
        opt.load_state_dict(st["opt"])
    if sched is not None:
        sched.load_state_dict(st["sched"])
    if scaler is not None and st.get("scaler") is not None:
        scaler.load_state_dict(st["scaler"])
    if restore_rng and st.get("rng") is not None:
        try:
            set_rng_state(st["rng"])
        except Exception:                 # a different device count: RNG state is not essential (sampling is seeded)
            pass
    return st


__all__ = ["Clock", "Dist", "all_mean", "any_flag", "dist_cleanup", "dist_setup", "load_state", "save_state", "unwrap"]
