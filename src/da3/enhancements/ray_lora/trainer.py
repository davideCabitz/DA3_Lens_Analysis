"""Training of enhancement #8 (docs/RAY_LORA.md §4); scripts/ray_lora_train.py is a thin wrapper.

The released DA3 with `attach`ed LoRA + ray embedding; only those train. One step = `groups_per_step` synthetic groups
per process ([wide views + zoom view], one size), loss = wide terms + w_zoom * zoom terms at one shared scale per pass
(group.terms), optional anchor = L1 of the wide views' log depth to the released model's (no zoom view, no gradient).
The arm decides the zoom view's pixels: "real" or "virtual" (rendered from the wide view: the token-matched control);
seed, groups, steps and schedule are identical between arms. Gradient checkpointing through the backbone.
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from da3.train_utils import lr_lambda, rng_state, save_checkpoint, set_rng_state
from da3.zoomtrain import Clock, PairConfig, ZoomPairSampler, all_mean, any_flag, dist_cleanup, dist_setup, unwrap

from . import group as G_
from .attach import RayLoraConfig, attach, load_trainable, released, save_adapter, trainable, trainable_state

KINDS = ("real", "virtual")


class _Groups(Dataset):
    def __init__(self, sampler):
        self.sampler = sampler

    def __len__(self):
        return 1 << 40

    def __getitem__(self, i):
        return self.sampler.group(int(i))


def samplers(cfg: dict, seed: int):
    pc = PairConfig(**{**cfg["pairs"], "zoom_like_wide": True})
    d = cfg["data"]
    tr = ZoomPairSampler.from_sources(d["sources"], pc, "train", d["val_fraction"], d["split_seed"], seed)
    va = ZoomPairSampler.from_sources(d["sources"], pc, "val", d["val_fraction"], d["split_seed"], cfg["val"]["seed"])
    return tr, va


def build(cfg: dict, device, model=None, attach_adapter: bool = True):
    if model is None:
        from da3.checkpoint_io import official_model

        model, _ = official_model(cfg["model"]["preset"], grad_checkpointing=True)
    model.to(device)
    if attach_adapter:
        attach(model, RayLoraConfig.from_dict(cfg["adapter"]), seed=cfg["seed"])
    return model


def step_loss(model, g: dict, arm: str, device, amp: bool, L: dict) -> tuple:
    n_wide = len(g["wide"])
    t = G_.tensors(g, arm, device)
    tr = G_.terms(G_.forward(model, t, rays=True, amp=amp), t, n_wide, True)
    if "wide_l1" not in tr:
        z = sum(p.sum() * 0 for p in trainable(unwrap(model)).values())
        return z, {"loss": 0.0}
    loss = G_.loss(tr, L["alpha"], L["w_zoom"])
    logs = {k: float(tr[k].detach()) for k in ("wide_l1", "wide_grad", "zoom_l1", "zoom_grad") if k in tr}
    if L.get("w_anchor", 0) > 0:
        tw = G_.tensors(g, "wide", device)
        with torch.no_grad(), released(unwrap(model)):
            ref = G_.forward(unwrap(model), tw, rays=False, amp=amp)
        cur = G_.forward(model, tw, rays=True, amp=amp)
        ok = (ref > 0) & (cur > 0)
        anc = (torch.log(cur.clamp_min(1e-6)) - torch.log(ref.clamp_min(1e-6))).abs()[ok].mean()
        loss = loss + L["w_anchor"] * anc
        logs["anchor"] = float(anc.detach())
    logs["loss"] = float(loss.detach())
    return loss, logs


def _save(path, model, opt, sched, scaler, step, extra):
    save_checkpoint(Path(path), model=trainable_state(unwrap(model)), opt=opt.state_dict(), sched=sched.state_dict(),
                    scaler=scaler.state_dict(), step=int(step), rng=rng_state(), extra=extra)


def train(cfg: dict, arm: str, run_dir: Path, resume: bool = True, device: str | None = None, steps: int | None = None,
          budget_h: float | None = None, log=print, model=None) -> dict:
    if arm not in KINDS:
        raise ValueError(f"arm must be one of {KINDS}")
    T, L = cfg["train"], cfg["loss"]
    steps = int(steps or T["steps"])
    budget_h = float(T["budget_h"] if budget_h is None else budget_h)
    d = dist_setup(device)
    torch.manual_seed(cfg["seed"] + d.rank)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tr, _ = samplers(cfg, cfg["seed"])
    base = build(cfg, d.device, model)
    params = list(trainable(base).values())
    net = base
    if d.on:
        from torch.nn.parallel import DistributedDataParallel as DDP

        net = DDP(base, device_ids=[d.local_rank])
    opt = torch.optim.AdamW(params, lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(T["warmup"], steps, T["min_lr_ratio"]))
    amp = bool(T["amp"]) and d.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, last = 0, run_dir / "last.pt"
    if resume and last.exists():
        st = torch.load(last, map_location="cpu", weights_only=False)
        load_trainable(base, st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        try:
            set_rng_state(st["rng"])
        except Exception:
            pass
        start = int(st["step"])
        if d.main:
            log(f"resumed from {last} at step {start}")
    Gs, world = int(T["groups_per_step"]), d.world
    idx = [(s * world + d.rank) * Gs + j for s in range(start, steps) for j in range(Gs)]
    nw = int(T["workers"])
    loader = DataLoader(_Groups(tr), batch_size=None, sampler=idx, num_workers=nw, prefetch_factor=4 if nw else None)
    clock = Clock(budget_h, T["ckpt_every_min"])
    logf = open(run_dir / "log.jsonl", "a", encoding="utf-8") if d.main else None
    status, step, it, t0 = "done", start, iter(loader), time.time()
    base.train()
    try:
        while step < steps:
            acc = {}
            for j in range(Gs):
                g = next(it)
                ctx = net.no_sync() if (d.on and j < Gs - 1) else contextlib.nullcontext()
                with ctx:
                    loss, logs = step_loss(net, g, arm, d.device, amp, L)
                    scaler.scale(loss / Gs).backward()
                for k, v in logs.items():
                    acc[k] = acc.get(k, 0.0) + v / Gs
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, T["grad_clip"])
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % T["log_every"] == 0 or step == start + 1:
                acc = {k: all_mean(d, v) for k, v in sorted(acc.items())}
                if d.main:
                    rec = {"step": step, "lr": sched.get_last_lr()[0], "h": round(clock.elapsed_h(), 4),
                           "s_per_step": (time.time() - t0) / (step - start), **acc}
                    logf.write(json.dumps(rec) + "\n")
                    logf.flush()
                    log(json.dumps(rec))
            if clock.checkpoint_due() and d.main:
                _save(last, base, opt, sched, scaler, step, {"arm": arm})
            if any_flag(d, clock.out_of_time(margin_s=120)):
                status = "budget"
                break
    except BaseException:
        status = "error"                      # never "done": the notebook would read an untrained run (fix 2026-12-10)
        raise
    finally:
        if d.main:
            _save(last, base, opt, sched, scaler, step, {"arm": arm})
            save_adapter(run_dir / "adapter.pt", base, cfg["model"]["preset"],
                         meta={"arm": arm, "step": step, "steps": steps, "status": status, "seed": cfg["seed"]})
            (run_dir / "status.json").write_text(json.dumps({"arm": arm, "step": step, "steps": steps,
                                                             "status": status, "hours": clock.elapsed_h()}))
            logf.close()
        dist_cleanup(d)
    return {"step": step, "steps": steps, "status": status}


__all__ = ["KINDS", "build", "samplers", "step_loss", "train"]
