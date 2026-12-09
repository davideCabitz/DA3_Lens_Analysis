"""Arms and constants of enhancement #6 (poisson_zoom, docs/POISSON_ZOOM.md); defaults = the frozen config
`configs/poisson_zoom_analysis.yaml` (method block)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

# pz_gtcam: level 1 with the GT cameras (the headroom setting of #5's gate Z1, same level-2 views);
# pz: the deployable setting (DA3's own cameras). *_virtual: the token-matched virtual-zoom control, the same level-2
# views rendered from photos degraded to the wide frames' angular resolution (no real zoomed pixels).
ARMS = ("pz_gtcam", "pz_gtcam_virtual", "pz", "pz_virtual")
PROTOCOL_INPUT = "zoomnest:+zoom"          # the same +zoom protocol (and frozen plans) as enhancement #5
BASE_ARM = {"pz_gtcam": "zoomnest_gtcam", "pz_gtcam_virtual": "zoomnest_gtcam", "pz": "zoomnest", "pz_virtual": "zoomnest"}


@dataclass(frozen=True)
class PoissonZoomSpec:
    arm: str = "pz_gtcam"
    plan: str = ""                      # +zoom plan JSON of #5 (scripts/zoomnest_eval.py protocol); "" = no zoomed photos
    res: int = 504                      # level-1 processing size and level-2 tile side (as #5)
    lam: float = 0.01                   # screened-Poisson weight towards the wide depth (primary; ablation 0 / 0.1)
    tau: float = 0.05                   # occlusion edge: relative depth jump per fine pixel above which the wide
    #                                     gradient is kept
    max_upsample: int = 4               # fine-grid factor over the export grid: min(level-2 / frame focal, this)
    max_unknowns: int = 1_500_000       # the factor drops until the unknowns fit
    direct_max: int = 300_000           # direct sparse solve up to this many unknowns, else conjugate gradients
    cameras: str = "exact"              # level-2 views read through their exact virtual cameras | "nested"
    export: str = "level1"              # what the harness gets: "level1" (P0: fused post hoc from the meta) | "poisson"

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if self.cameras not in ("exact", "nested"):
            raise ValueError("cameras must be 'exact' or 'nested'")
        if self.export not in ("level1", "poisson"):
            raise ValueError("export must be 'level1' or 'poisson'")
        if self.lam < 0 or self.tau <= 0 or self.max_upsample < 1:
            raise ValueError("lam >= 0, tau > 0 and max_upsample >= 1 required")

    @property
    def virtual(self) -> bool:
        return self.arm.endswith("_virtual")

    @property
    def base_arm(self) -> str:
        return BASE_ARM[self.arm]

    @property
    def protocol_input(self) -> str:
        return PROTOCOL_INPUT

    # -- text form ("arm=pz_gtcam,plan=/x.json,lam=0.01")
    @classmethod
    def parse(cls, text: str) -> "PoissonZoomSpec":
        types = {f.name: str(f.type) for f in fields(cls)}
        kw = {}
        for item in (text or "").split(","):
            item = item.strip()
            if not item:
                continue
            k, _, v = item.partition("=")
            k = k.strip()
            if k not in types:
                raise ValueError(f"unknown poisson_zoom key {k!r} (known: {sorted(types)})")
            t = types[k]
            kw[k] = int(v) if t == "int" else float(v) if t == "float" else v.strip()
        return cls(**kw)

    def to_text(self) -> str:
        d, ref = asdict(self), asdict(PoissonZoomSpec())
        keys = ["arm", "plan"] + [k for k in d if k not in ("arm", "plan") and d[k] != ref[k]]
        return ",".join(f"{k}={d[k]}" for k in keys if not (k == "plan" and not d[k]))

    def with_(self, **kw) -> "PoissonZoomSpec":
        return replace(self, **kw)
