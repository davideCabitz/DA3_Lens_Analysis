"""Arms of enhancement #8 (ray_lora, docs/RAY_LORA.md) on #5's "+zoom" benchmark protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

# rl: the adapter trained on real zoom pixels, run with the real zoomed photos; rl_virtual: the adapter trained on
# virtual zoom views, run with virtual zoomed photos (#6's control: area-down to the wide angular resolution, bicubic
# up); *_gtcam: GT cameras for the export (scale-aligned depth), as #5 / #6.
ARMS = ("rl", "rl_virtual", "rl_gtcam", "rl_gtcam_virtual")
PROTOCOL_INPUT = "zoomnest:+zoom"


@dataclass(frozen=True)
class RayLoraSpec:
    arm: str = "rl"
    plan: str = ""                      # +zoom plan JSON of #5; "" = no zoomed photos (the released model)
    ckpt: str = ""                      # adapter.pt (scripts/ray_lora_train.py); "" = released (nothing attached)
    res: int = 504
    zoom_threshold: float = 1.5

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")

    @property
    def virtual(self) -> bool:
        return self.arm.endswith("_virtual")

    @property
    def gtcam(self) -> bool:
        return "_gtcam" in self.arm

    @property
    def protocol_input(self) -> str:
        return PROTOCOL_INPUT

    @classmethod
    def parse(cls, text: str) -> "RayLoraSpec":
        types = {f.name: str(f.type) for f in fields(cls)}
        kw = {}
        for item in (text or "").split(","):
            item = item.strip()
            if not item:
                continue
            k, _, v = item.partition("=")
            k = k.strip()
            if k not in types:
                raise ValueError(f"unknown ray_lora key {k!r} (known: {sorted(types)})")
            t = types[k]
            kw[k] = int(v) if t == "int" else float(v) if t == "float" else v.strip()
        return cls(**kw)

    def to_text(self) -> str:
        d, ref = asdict(self), asdict(RayLoraSpec())
        keys = ["arm", "plan", "ckpt"] + [k for k in d if k not in ("arm", "plan", "ckpt") and d[k] != ref[k]]
        return ",".join(f"{k}={d[k]}" for k in keys if not (k in ("plan", "ckpt") and not d[k]))

    def with_(self, **kw) -> "RayLoraSpec":
        return replace(self, **kw)
