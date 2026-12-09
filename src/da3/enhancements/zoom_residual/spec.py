"""Arms and constants of enhancement #7 (zoom_residual, docs/ZOOM_RESIDUAL.md); defaults = the draft config
`configs/zoom_residual_analysis.yaml` (method block)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

# zr: the head on the real zoomed pixels; zr_virtual: the virtual-zoom control (a head trained and run on zoom views
# rendered from the wide image: same field of view, same tokens, no real extra pixels). *_gtcam: level 1 with GT
# cameras (the residual itself never uses cameras: the zoom -> frame map comes from the known intrinsics).
ARMS = ("zr", "zr_virtual", "zr_gtcam", "zr_gtcam_virtual")
PROTOCOL_INPUT = "zoomnest:+zoom"


@dataclass(frozen=True)
class ZoomResidualSpec:
    arm: str = "zr"
    plan: str = ""                      # +zoom plan JSON of #5; "" = no zoomed photos
    ckpt: str = ""                      # trained head (scripts/zoom_residual_train.py: head.pt); "" = untrained (zero)
    res: int = 504                      # level-1 processing size (released) and the zoom view's longest side
    delta_max: float = 0.1              # |log-depth residual| <= 0.1
    taper_px: int = 32                  # residual ramps in over the zoom view's outer 32 px
    zoom_threshold: float = 1.5         # as #5

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if self.delta_max <= 0 or self.taper_px < 0:
            raise ValueError("delta_max > 0 and taper_px >= 0 required")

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
    def parse(cls, text: str) -> "ZoomResidualSpec":
        types = {f.name: str(f.type) for f in fields(cls)}
        kw = {}
        for item in (text or "").split(","):
            item = item.strip()
            if not item:
                continue
            k, _, v = item.partition("=")
            k = k.strip()
            if k not in types:
                raise ValueError(f"unknown zoom_residual key {k!r} (known: {sorted(types)})")
            t = types[k]
            kw[k] = int(v) if t == "int" else float(v) if t == "float" else v.strip()
        return cls(**kw)

    def to_text(self) -> str:
        d, ref = asdict(self), asdict(ZoomResidualSpec())
        keys = ["arm", "plan", "ckpt"] + [k for k in d if k not in ("arm", "plan", "ckpt") and d[k] != ref[k]]
        return ",".join(f"{k}={d[k]}" for k in keys if not (k in ("plan", "ckpt") and not d[k]))

    def with_(self, **kw) -> "ZoomResidualSpec":
        return replace(self, **kw)
