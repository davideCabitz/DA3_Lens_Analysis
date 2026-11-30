"""Arms and constants of enhancement #5 (ZoomNest, docs/ZOOMNEST.md); defaults = the frozen config
`configs/zoomnest_analysis.yaml` (method block)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

ARMS = ("released_1x", "released", "fuse_only", "zoomnest", "zoomnest_x2", "released_hi", "zoomnest_gtcam",
        "zoomnest_view", "zoomnest_mono", "zoomnest_mixed")
LEVEL2_ARMS = ("zoomnest", "zoomnest_x2", "zoomnest_gtcam", "zoomnest_view", "zoomnest_mono", "zoomnest_mixed")
PROTOCOL_INPUT = "zoomnest:+zoom"


@dataclass(frozen=True)
class ZoomNestSpec:
    arm: str = "zoomnest"
    plan: str = ""                      # protocol plan JSON (scripts/zoomnest_eval.py protocol); "" = no zoomed photos
    res: int = 504                      # level-1 processing size and level-2 tile side
    zoom_threshold: float = 1.5
    roi_lo_pct: float = 5.0
    roi_hi_pct: float = 95.0
    roi_margin: float = 0.10
    merge_iou: float = 0.30
    visibility_min: float = 0.50
    lam: float = 1.0                    # f2 = lam * f_zoom(res); zoomnest_x2 -> 2
    max_upscale: float = 2.0
    min_roi_px: int = 224
    max_views: int = 16                 # lam = 1 (tiles count as views)
    max_tiles: int = 32                 # lam = 2
    tile_overlap: float = 0.10
    nest: str = "block"                 # block | view
    block_residual_max: float = 0.10
    view_inliers_min: float = 0.50
    footprint_ratio: float = 2.0
    blend_band: float = 0.05
    max_res_hi: int = 1008              # released_hi: uniform resolution cap

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if self.nest not in ("block", "view"):
            raise ValueError("nest must be 'block' or 'view'")

    # -- per-arm settings (the arm decides; explicit keys in the spec text may not contradict it)
    @property
    def eff_lam(self) -> float:
        return 2.0 if self.arm == "zoomnest_x2" else float(self.lam)

    @property
    def eff_nest(self) -> str:
        return "view" if self.arm in ("zoomnest_view", "zoomnest_mono") else self.nest

    @property
    def cap(self) -> int:
        return self.max_tiles if self.eff_lam > 1.0 else self.max_views

    @property
    def level2(self) -> bool:
        return self.arm in LEVEL2_ARMS

    @property
    def protocol_input(self):
        return None if self.arm == "released_1x" else PROTOCOL_INPUT

    # -- text form ("arm=zoomnest,plan=/x.json,res=504")
    @classmethod
    def parse(cls, text: str) -> "ZoomNestSpec":
        types = {f.name: f.type for f in fields(cls)}
        kw = {}
        for item in (text or "").split(","):
            item = item.strip()
            if not item:
                continue
            k, _, v = item.partition("=")
            k = k.strip()
            if k not in types:
                raise ValueError(f"unknown ZoomNest key {k!r} (known: {sorted(types)})")
            t = str(types[k])
            kw[k] = int(v) if t == "int" else float(v) if t == "float" else v.strip()
        return cls(**kw)

    def to_text(self) -> str:
        d, ref = asdict(self), asdict(ZoomNestSpec())
        keys = ["arm", "plan"] + [k for k in d if k not in ("arm", "plan") and d[k] != ref[k]]
        return ",".join(f"{k}={d[k]}" for k in keys if not (k == "plan" and not d[k]))

    def with_arm(self, arm: str) -> "ZoomNestSpec":
        return replace(self, arm=arm)
