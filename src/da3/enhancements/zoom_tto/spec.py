"""Arms and constants of enhancement #9 (zoom_tto, docs/ZOOM_TTO.md); defaults = the draft config's method block."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

from .tto import TTOConfig

# zt: TTO with the real zoomed pixels; zt_virtual: the same TTO with #7's virtual zoom view (rendered from the frame's
# level-1 pixels: same field of view and grid, no real extra pixels); *_gtcam: level 1 with GT cameras.
ARMS = ("zt", "zt_virtual", "zt_gtcam", "zt_gtcam_virtual")
PROTOCOL_INPUT = "zoomnest:+zoom"


@dataclass(frozen=True)
class ZoomTTOSpec:
    arm: str = "zt"
    plan: str = ""
    res: int = 504                      # level-1 processing size and the zoom view's longest side
    iters: int = 60
    lr: float = 0.05
    grid: int = 4
    delta_max: float = 0.1
    taper_px: int = 32
    tv: float = 0.05
    w_feat: float = 0.5
    feat_blocks: int = 2                # early DINOv2 features: output of the first 2 backbone blocks
    n_nbr: int = 4
    nbr_res: int = 1008                 # neighbour photos at this longest side (from the full-resolution photos)
    pose_refine: int = -1               # -1 = auto: on with level-1 cameras, off with GT cameras
    zoom_threshold: float = 1.5

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if self.iters < 0 or self.delta_max <= 0 or self.n_nbr < 1 or self.grid < 1:
            raise ValueError("iters >= 0, delta_max > 0, n_nbr >= 1, grid >= 1 required")

    @property
    def virtual(self) -> bool:
        return self.arm.endswith("_virtual")

    @property
    def gtcam(self) -> bool:
        return "_gtcam" in self.arm

    @property
    def protocol_input(self) -> str:
        return PROTOCOL_INPUT

    def tto(self) -> TTOConfig:
        refine = (not self.gtcam) if self.pose_refine < 0 else bool(self.pose_refine)
        return TTOConfig(grid=self.grid, iters=self.iters, lr=self.lr, delta_max=self.delta_max,
                         taper_px=self.taper_px, tv=self.tv, w_feat=self.w_feat, pose_refine=refine)

    @classmethod
    def parse(cls, text: str) -> "ZoomTTOSpec":
        types = {f.name: str(f.type) for f in fields(cls)}
        kw = {}
        for item in (text or "").split(","):
            item = item.strip()
            if not item:
                continue
            k, _, v = item.partition("=")
            k = k.strip()
            if k not in types:
                raise ValueError(f"unknown zoom_tto key {k!r} (known: {sorted(types)})")
            t = types[k]
            kw[k] = int(v) if t == "int" else float(v) if t == "float" else v.strip()
        return cls(**kw)

    def to_text(self) -> str:
        d, ref = asdict(self), asdict(ZoomTTOSpec())
        keys = ["arm", "plan"] + [k for k in d if k not in ("arm", "plan") and d[k] != ref[k]]
        return ",".join(f"{k}={d[k]}" for k in keys if not (k == "plan" and not d[k]))

    def with_(self, **kw) -> "ZoomTTOSpec":
        return replace(self, **kw)
