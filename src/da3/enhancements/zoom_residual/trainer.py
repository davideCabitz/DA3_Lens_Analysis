"""Training and validation of enhancement #7's head (docs/ZOOM_RESIDUAL.md §4-5); scripts/zoom_residual_train.py and
scripts/zoom_residual_eval.py are thin wrappers.

One step = `groups_per_step` synthetic groups per process (src/da3/zoomtrain/pairs.py), each through the frozen wide
pass, the frozen zoom features and the head; groups differ in shape, so gradients accumulate over them (DDP syncs on
the last one). The arm decides the zoom view's pixels: "real" (native pixels) or "virtual" (rendered from the wide
view: the token-matched control). Everything else (groups, seed, steps, schedule) is identical between arms.
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from da3.train_utils import lr_lambda
from da3.zoomtrain import (Clock, PairConfig, ZoomPairSampler, all_mean, any_flag, dist_cleanup, dist_setup,
                           load_state, save_state, unwrap)

from .frozen import wide_pass
from .loss import zoom_loss
from .model import ZoomResidual

KINDS = ("real", "virtual")


class _Groups(Dataset):
    def __init__(self, sampler: ZoomPairSampler):
        self.sampler = sampler

    def __len__(self):
        return 1 << 40

    def __getitem__(self, i):
        return self.sampler.group(int(i))


def to_tensors(g: dict, kind: str, device) -> dict:
    """Group (numpy) -> model inputs on `device`; kind picks the zoom pixels ("real" | "virtual")."""
    if kind not in KINDS:
        raise ValueError(kind)
    dev = torch.device(device)
    wide = torch.from_numpy(np.ascontiguousarray(g["wide"])).to(dev).permute(0, 3, 1, 2)[None].float() / 255.0
    z = g["zoom_real"] if kind == "real" else g["zoom_virtual"]
    zoom = torch.from_numpy(np.ascontiguousarray(z)).to(dev).permute(2, 0, 1)[None].float() / 255.0
    return {"wide": wide, "zoom": zoom, "z2w": torch.from_numpy(np.asarray(g["zoom_to_wide"], np.float64)[None]).to(dev),
            "gt": torch.from_numpy(np.asarray(g["zoom_gt"], np.float32)[None]).to(dev)}


def group_loss(net: ZoomResidual, g: dict, kind: str, device, amp: bool, alpha: float, wide=None) -> dict:
    t = to_tensors(g, kind, device)
    with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=amp and torch.device(device).type == "cuda"):
        out = net(t["wide"], t["zoom"], t["z2w"], amp=amp, wide=wide)
    res = zoom_loss(out["d_final"].float(), out["d_wide"].float(), t["gt"], out["valid"], alpha=alpha)
    res["delta_abs"] = float(out["delta"].detach().abs().float().mean())
    return res


@torch.no_grad()
def evaluate(nets: dict, sampler: ZoomPairSampler, n: int, device, amp: bool = True, alpha: float = 1.0) -> list:
    """Per-group metrics on groups 0..n-1 of a (validation) sampler. nets: {name: (ZoomResidual, kind)}; the wide
    reference ("wide", delta = 0) comes with every group. One shared frozen wide pass per group."""
    rows = []
    for i in range(n):
        g = sampler.group(i)
        any_net = next(iter(nets.values()))[0]
        t = to_tensors(g, "real", device)
        wp = wide_pass(any_net.frozen, t["wide"], amp=amp)
        one = {k: v[:, :1] for k, v in wp.items() if k in ("depth", "conf", "feat")}
        row = {"index": i, "scene": g["scene"], "source": g["source"], "zoom": g["zoom"],
               "native_over_wide": g["native_over_wide"], "n_wide": int(len(g["wide"]))}
        for name, (net, kind) in nets.items():
            net.head.eval()
            r = group_loss(net, g, kind, device, amp, alpha, wide=one)
            row[name] = {"l1": r["l1"], "grad": r["grad"], "delta_abs": r["delta_abs"], "n": r["n"]}
            row["wide"] = {"l1": r["l1_wide"], "grad": r["grad_wide"], "delta_abs": 0.0, "n": r["n"]}
        rows.append(row)
    return rows


def summarise(rows: list) -> dict:
    names = [k for k in rows[0] if isinstance(rows[0][k], dict)] if rows else []
    return {k: {m: float(np.nanmean([r[k][m] for r in rows if r[k]["n"] > 0])) for m in ("l1", "grad", "delta_abs")}
            for k in names}


def build(cfg: dict, device, model=None):
    """Frozen DA3 (the released weights of cfg.model.preset, or `model`, e.g. a test model) + a fresh head."""
    if model is None:
        from da3.checkpoint_io import official_model

        model, _ = official_model(cfg["model"]["preset"])
    model.to(device)
    h = cfg["head"]
    net = ZoomResidual(model, delta_max=h["delta_max"], taper_px=h["taper_px"], proj=h["proj"],
                       widths=tuple(h["widths"]))
    net.head.to(device)
    return net


def samplers(cfg: dict, seed: int):
    pc = PairConfig(**cfg["pairs"])
    d = cfg["data"]
    tr = ZoomPairSampler.from_sources(d["sources"], pc, "train", d["val_fraction"], d["split_seed"], seed)
    va = ZoomPairSampler.from_sources(d["sources"], pc, "val", d["val_fraction"], d["split_seed"], cfg["val"]["seed"])
    return tr, va


def train(cfg: dict, arm: str, run_dir: Path, resume: bool = True, device: str | None = None, steps: int | None = None,
          budget_h: float | None = None, log=print, model=None) -> dict:
    if arm not in KINDS:
        raise ValueError(f"arm must be one of {KINDS}")
    T = cfg["train"]
    steps = int(steps or T["steps"])
    budget_h = float(T["budget_h"] if budget_h is None else budget_h)
    d = dist_setup(device)
    torch.manual_seed(cfg["seed"] + d.rank)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tr, va = samplers(cfg, cfg["seed"])
    net = build(cfg, d.device, model)
    head = net.head
    if d.on:
        from torch.nn.parallel import DistributedDataParallel as DDP

        net.head = DDP(head, device_ids=[d.local_rank])
    opt = torch.optim.AdamW(head.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(T["warmup"], steps, T["min_lr_ratio"]))
    amp = bool(T["amp"]) and d.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start = 0
    last = run_dir / "last.pt"
    if resume and last.exists():
        st = load_state(last, head, opt, sched, scaler if amp else None)
        start = int(st["step"])
        if d.main:
            log(f"resumed from {last} at step {start}")
    G, world = int(T["groups_per_step"]), d.world
    idx = [(s * world + d.rank) * G + j for s in range(start, steps) for j in range(G)]
    nw = int(T["workers"])
    loader = DataLoader(_Groups(tr), batch_size=None, sampler=idx, num_workers=nw,
                        prefetch_factor=4 if nw else None)
    clock = Clock(budget_h, T["ckpt_every_min"])
    vclock = Clock(0, cfg["val"]["every_min"])
    logf = open(run_dir / "log.jsonl", "a", encoding="utf-8") if d.main else None
    status, step, it, t_step = "done", start, iter(loader), time.time()
    head.train()
    try:
        while step < steps:
            acc = {"loss": 0.0, "l1": 0.0, "grad": 0.0, "l1_wide": 0.0, "grad_wide": 0.0, "delta_abs": 0.0}
            for j in range(G):
                g = next(it)
                ctx = net.head.no_sync() if (d.on and j < G - 1) else contextlib.nullcontext()
                with ctx:
                    r = group_loss(net, g, arm, d.device, amp, cfg["loss"]["alpha"])
                    scaler.scale(r["loss"] / G).backward()
                for k in acc:
                    acc[k] += float(r[k].detach() if torch.is_tensor(r[k]) else r[k]) / G
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head.parameters(), T["grad_clip"])
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % T["log_every"] == 0 or step == start + 1:
                acc = {k: all_mean(d, v) for k, v in acc.items()}
                if d.main:
                    rec = {"step": step, "lr": sched.get_last_lr()[0], "h": round(clock.elapsed_h(), 4),
                           "s_per_step": (time.time() - t_step) / (step - start), **acc}
                    logf.write(json.dumps(rec) + "\n")
                    logf.flush()
                    log(json.dumps(rec))
            if clock.checkpoint_due() and d.main:
                save_state(last, head, opt, sched, scaler if amp else None, step, {"arm": arm})
            if vclock.checkpoint_due() and d.main:
                head.eval()
                s = summarise(evaluate({arm: (net_eval(net), arm)}, va, 60, d.device, amp, cfg["loss"]["alpha"]))
                head.train()
                logf.write(json.dumps({"step": step, "val60": s}) + "\n")
                logf.flush()
                log(f"val60 step {step}: {json.dumps(s)}")
            if any_flag(d, clock.out_of_time(margin_s=120)):
                status = "budget"
                break
    except BaseException:
        status = "error"                      # never "done": the notebook would read an untrained run (fix 2026-12-10)
        raise
    finally:
        if d.main:
            save_state(last, head, opt, sched, scaler if amp else None, step, {"arm": arm})
            torch.save({"head": unwrap(head).state_dict(), "arm": arm, "step": step, "steps": steps, "status": status,
                        "preset": cfg["model"]["preset"], "head_cfg": cfg["head"], "seed": cfg["seed"]},
                       run_dir / "head.pt")
            (run_dir / "status.json").write_text(json.dumps({"arm": arm, "step": step, "steps": steps,
                                                             "status": status, "hours": clock.elapsed_h()}))
            logf.close()
        dist_cleanup(d)
    return {"step": step, "steps": steps, "status": status}


def net_eval(net: ZoomResidual) -> ZoomResidual:
    """The same net with the head unwrapped from DDP (evaluation on one rank must not all-reduce)."""
    if hasattr(net.head, "module"):
        e = ZoomResidual.__new__(ZoomResidual)
        torch.nn.Module.__init__(e)
        e.da3 = net.da3
        e.head = net.head.module
        return e
    return net


def load_head(net: ZoomResidual, path) -> dict:
    st = torch.load(path, map_location="cpu", weights_only=False)
    net.head.load_state_dict(st["head"])
    net.head.eval()
    return st


__all__ = ["KINDS", "build", "evaluate", "group_loss", "load_head", "samplers", "summarise", "to_tensors", "train"]
