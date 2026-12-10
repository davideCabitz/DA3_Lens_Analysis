"""Attach / switch / save the trainable parts of enhancement #8 on a released DA3 (docs/RAY_LORA.md §3).

`attach(model, cfg)`: LoRA (da3.lora) on the backbone's L_g blocks, LoRAConv1x1 on the Dual-DPT 1x1 convolutions,
and the RayEmbed with its forward pre-hook on block `alt_start`; every other parameter is frozen. `set_rays(model, K)`
gives the hook the known intrinsics of the next forward (B, S, 3, 3) in pixels of the input size; `None` = no
embedding. `enabled(model, False)`: the released model bit-identically (LoRA off, no embedding).
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from da3.lora import LoRAConfig, LoRALinear, inject_lora

from .layers import LoRAConv1x1, RayEmbed

FORMAT = "da3-ray-lora/1"


@dataclass
class RayLoraConfig:
    rank: int = 16
    alpha: float = 16.0
    blocks: str = "lg"                  # "lg" = every block from alt_start (the L_g segment); "cross" = cross-view only
    targets: tuple = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
    head: tuple = ("projects.0", "projects.1", "projects.2", "projects.3", "depth_fusion.blocks.0.out_conv",
                   "depth_fusion.blocks.1.out_conv", "depth_fusion.blocks.2.out_conv", "depth_fusion.blocks.3.out_conv")
    ray_embed: bool = True
    n_freq: int = 6
    hidden: int = 128
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "RayLoraConfig":
        d = {k: tuple(v) if isinstance(v, list) else v for k, v in dict(d or {}).items()}
        return cls(**d)

    def to_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


def block_ids(model, cfg: RayLoraConfig) -> list:
    bb = model.backbone
    ids = list(range(bb.alt_start, len(bb.blocks)))
    if cfg.blocks == "cross":
        ids = [i for i in ids if bb.is_cross_view(i)]
    elif cfg.blocks != "lg":
        raise ValueError(f"blocks must be 'lg' or 'cross', got {cfg.blocks!r}")
    return ids


def _add_rays(st, x):
    """x + the ray embedding on the patch tokens (unchanged when no rays are set or the adapter is off)."""
    K = st.get("K")
    if K is None or not st.get("enabled", True):
        return x
    B, S = K.shape[:2]
    hw, p, ns, emb_mod = st["hw"], st["patch"], st["n_special"], st["embed"]
    emb = emb_mod(K.to(x.device), hw, p).to(x.dtype)                     # (B, S, N, C)
    N = emb.shape[2]
    if x.shape[0] == B * S:                                                # within-view layout (B*S, ns+N, C)
        x = torch.cat([x[:, :ns], x[:, ns:] + emb.reshape(B * S, N, -1)], 1)
    else:                                                                  # cross-view layout (B, S*(ns+N), C)
        xv = x.reshape(B, S, ns + N, -1)
        x = torch.cat([xv[:, :, :ns], xv[:, :, ns:] + emb], 2).reshape(B, S * (ns + N), -1)
    return x


def _wrap_run_block(bb, target):
    """The embedding is added by the backbone's block runner, *outside* the block's gradient checkpoint: a
    checkpointed backward recomputes only the block, never the ray state (a forward pre-hook on the block ran
    inside the checkpoint and broke notebook 17's first run, 2026-12-10)."""
    orig = bb._run_block

    def run(blk, x, pos):
        if blk is target:
            x = _add_rays(target._ray_state, x)
        return orig(blk, x, pos)

    bb._run_block = run


def attach(model, cfg: RayLoraConfig | dict | None = None, seed: int = 0) -> dict:
    cfg = cfg if isinstance(cfg, RayLoraConfig) else RayLoraConfig.from_dict(cfg or {})
    if getattr(model, "ray_lora_config", None) is not None:
        raise RuntimeError("ray_lora already attached")
    for k, name in enumerate(cfg.head):
        parent_name, _, child = name.rpartition(".")
        parent = model.head.get_submodule(parent_name)
        g = torch.Generator().manual_seed(int(seed) * 7919 + 101 + k)
        setattr(parent, child, LoRAConv1x1(getattr(parent, child), cfg.rank, cfg.alpha, generator=g))
    inject_lora(model, LoRAConfig(rank=cfg.rank, alpha=cfg.alpha, blocks=tuple(block_ids(model, cfg)),
                                  targets=tuple(cfg.targets)), seed=seed, freeze_base=True)
    bb = model.backbone
    dev = next(model.parameters()).device
    model.ray_embed = RayEmbed(bb.embed_dim, cfg.n_freq, cfg.hidden).to(dev) if cfg.ray_embed else None
    blk = bb.blocks[bb.alt_start]
    blk._ray_state = {"K": None, "hw": None, "patch": bb.patch_size, "n_special": bb.n_special,
                      "embed": model.ray_embed, "enabled": True}
    if model.ray_embed is not None:
        _wrap_run_block(bb, blk)
        for p in model.ray_embed.parameters():
            p.requires_grad_(True)
    model.ray_lora_config = cfg
    return {"trainable": sum(p.numel() for p in trainable(model).values()), "blocks": block_ids(model, cfg)}


def _base(model):
    return getattr(model, "module", model)          # DistributedDataParallel -> the model


def _state(model):
    bb = _base(model).backbone
    return bb.blocks[bb.alt_start]._ray_state


def set_rays(model, K: torch.Tensor | None, hw=None):
    """Known intrinsics (B, S, 3, 3) for the next forward (pixels of an input of size hw), or None. They stay set
    until the next call (a checkpointed backward recomputes the hooked block with them)."""
    model = _base(model)
    if not is_attached(model):
        if K is not None:
            raise RuntimeError("set_rays: ray_lora is not attached to this model")
        return
    st = _state(model)
    st["K"] = None if K is None else K.float()
    st["hw"] = None if hw is None else (int(hw[0]), int(hw[1]))


def enabled(model, flag: bool):
    model = _base(model)
    for m in model.modules():
        if isinstance(m, (LoRALinear, LoRAConv1x1)):
            m.lora_enabled = bool(flag)
    _state(model)["enabled"] = bool(flag)


@contextlib.contextmanager
def released(model):
    """The released DA3 inside the block (LoRA and embedding off), then the previous switch state."""
    if not is_attached(model):
        yield model
        return
    was = _state(model)["enabled"]
    enabled(model, False)
    try:
        yield model
    finally:
        enabled(model, was)


def trainable(model) -> dict:
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def trainable_state(model) -> dict:
    return {n: p.detach().cpu().clone() for n, p in trainable(model).items()}


def load_trainable(model, state: dict):
    own = trainable(model)
    missing, extra = set(own) - set(state), set(state) - set(own)
    if missing or extra:
        raise KeyError(f"adapter mismatch: missing {sorted(missing)[:4]}, unexpected {sorted(extra)[:4]}")
    with torch.no_grad():
        for n, p in own.items():
            p.copy_(state[n].to(p.device, p.dtype))


def save_adapter(path, model, preset: str, base_sha256: str | None = None, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format": FORMAT, "config": model.ray_lora_config.to_dict(), "preset": preset,
                "base_sha256": base_sha256, "tensors": trainable_state(model), "meta": meta or {}}, tmp)
    tmp.replace(path)
    return path


def load_adapter(model, path, attach_if_needed: bool = True) -> dict:
    st = torch.load(path, map_location="cpu", weights_only=False)
    if st.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    if getattr(model, "ray_lora_config", None) is None:
        if not attach_if_needed:
            raise RuntimeError("model has no ray_lora attached")
        attach(model, st["config"])
    load_trainable(model, st["tensors"])
    return st


def is_attached(model: nn.Module) -> bool:
    return getattr(_base(model), "ray_lora_config", None) is not None


__all__ = ["FORMAT", "RayLoraConfig", "attach", "block_ids", "enabled", "is_attached", "load_adapter", "load_trainable",
           "released", "save_adapter", "set_rays", "trainable", "trainable_state"]
