"""Figures for the enhancement #5 (ZoomNest) slides (reports/slides_enhancement_5_zoomnest.md).

Reads the committed Z1 records (reports/figures/zoomnest/z1_da3-small/analysis.json, diagnostic.json). Numbers that
those records do not hold are taken from the docs, each with its source next to it:
- #4 D1 / v3 (LENS.md §12 "Plan v2", "Plan v3"): per-view gradient errors on HiRoom 2x, DA3-Small;
- the per-zoom Z1 ratios and the HiRoom CI (ZOOMNEST.md §14, fourth and sixth attempts).

Plotting only; no model, no evaluation. Usage:
    python scripts/zoomnest_slide_figures.py [--out reports/figures/zoomnest/slides]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
Z1 = ROOT / "reports" / "figures" / "zoomnest" / "z1_da3-small"

# Colours of the Canva deck (slides 1-16): Trento red, numbered-panel headings, pastel panels with a darker edge.
INK = "#111111"
MUTE = "#5f6770"
GREY = "#a9b0b7"
RED = "#c8102e"
BLUE = "#1f7fc4"
GREEN = "#2e9e5b"
ORANGE = "#e8792a"
PANEL = {"blue": ("#d4eef8", "#6cc3e2"), "green": ("#d3efdf", "#62bf8d"), "peach": ("#fde2c6", "#f3a65f"),
         "pink": ("#fbd3dc", "#ee8197"), "lilac": ("#e7daf3", "#b48fd8"), "grey": ("#f1f3f5", "#c3c9cf")}
HEAD = {"blue": BLUE, "green": GREEN, "peach": ORANGE, "pink": RED, "lilac": "#8a56c2", "grey": MUTE}

# LENS.md §12 "Plan v3", per-view files, HiRoom 2x, DA3-Small [official] (mean log-depth gradient error).
V3 = {"padded": 0.00451, "control": 0.00173, "nested": 0.00174}
# ZOOMNEST.md §14: HiRoom-only Z1 ratio and CI (fourth attempt); per-zoom point estimates (sixth attempt).
HIROOM_2X = (1.15, 1.07, 1.24)
ETH3D_2X = 1.57
ETH3D_5X = 1.34

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": "white", "figure.facecolor": "white"})


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.savefig(p, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", p.relative_to(ROOT))


def fig_tokens(out: Path) -> None:
    """Slide 1: where #4's D1 gain came from (v3 control)."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    labels = ["zoomed view in the\npadded pass\n(few tokens on it)", "second pass, full grid,\nsame view blurred\n(more tokens, no new pixels)",
              "second pass, full grid,\nreal pixels\n(more tokens + new pixels)"]
    vals = [V3["padded"], V3["control"], V3["nested"]]
    cols = [GREY, BLUE, BLUE]
    x = range(3)
    bars = ax.bar(x, [v * 1000 for v in vals], color=cols, width=0.6)
    bars[1].set_alpha(0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1000 + 0.08, f"{v * 1000:.2f}", ha="center", va="bottom", fontsize=15)
    ax.set_xticks(list(x), labels, fontsize=13)
    ax.set_ylabel("fine-structure error (×10⁻³)")
    ax.set_ylim(0, 5.6)
    ax.annotate("", xy=(0.82, 2.0), xytext=(0.34, 4.3), arrowprops=dict(arrowstyle="->", color=INK, lw=1.8))
    ax.text(0.62, 3.95, "more tokens:\nerror more than halved", fontsize=15, fontweight="bold", color=BLUE)
    ax.annotate("", xy=(1.85, 2.4), xytext=(1.15, 2.4), arrowprops=dict(arrowstyle="->", color=INK, lw=1.8))
    ax.text(1.5, 2.65, "real pixels: no change\n(−0.4% of the gain)", ha="center", fontsize=14, fontweight="bold", color=RED)
    fig.text(0.01, -0.12, "DA3-Small [official], HiRoom 2×, 30 scenes, per-view means (LENS.md §12, plan v3). "
             "Lower is better.", fontsize=11, color=MUTE)
    _save(fig, out, "s1_tokens_not_pixels.png")


def _box(ax, x, y, w, h, title, body, colour, lw=2.0):
    fc, ec = PANEL[colour]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=14.5, fontweight="bold", color=HEAD[colour])
    ax.text(x + w / 2, y + h - 0.66, body, ha="center", va="top", fontsize=11.5, color=INK, linespacing=1.35)


def fig_pipeline(out: Path) -> None:
    """Slide 2: the five steps."""
    fig, ax = plt.subplots(figsize=(15, 3.9))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 3.9)
    ax.axis("off")
    steps = [
        ("① Recognise", "a photo is zoomed if its\nfocal length is ≥ 1.5×\nthe main lens\n(EXIF)", "lilac"),
        ("② Level 1", "released DA3 on all\nphotos at 504 px\n(unchanged; its cameras\nare the final cameras)", "blue"),
        ("③ Region in 3D", "level-1 surface seen\ninside the zoomed\nphoto's viewing rays\n(not its own depth)", "green"),
        ("④ Level 2", "one extra DA3 pass over\nvirtual zoom views of\nevery photo that sees\nthe region, one angular\nresolution, full-res pixels", "peach"),
        ("⑤ Nest", "level 2 placed as one\nblock (one Sim(3));\nits depth replaces the\nregion (5% blend band)", "pink"),
    ]
    w, h, gap, y = 2.6, 2.6, 0.45, 1.05
    for i, (t, b, fc) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        _box(ax, x, y, w, h, t, b, fc)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.03, y + h / 2), (x + w + gap - 0.03, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.6))
    ax.text(0.1, 0.55, "⇒ No zoomed photo: output bit-identical to the released DA3 (gate Z0 PASS, Small and Base)",
            fontsize=14, color=INK, fontweight="bold")
    ax.text(0.1, 0.12, "Fallback: a region whose block fit fails is nested view by view (scale / shift per view).",
            fontsize=12, color=MUTE)
    _save(fig, out, "s2_pipeline.png")


def fig_gates(out: Path) -> None:
    """Slide 3: the gate ladder, Z1 = stop."""
    fig, ax = plt.subplots(figsize=(14, 3.3))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    gates = [("Z0", "construction:\nno zoom =\nreleased", "green"),
             ("Z1", "headroom:\nGT cameras,\nCI ≤ 0.90,\nFAIL = stop", "pink"),
             ("Z2", "ZoomNest vs\nreleased (detail,\naccuracy, F1 / CD)", "grey"),
             ("Z3", "beyond the\nframing (λ = 2)", "grey"),
             ("Z4", "focus vs uniform\n(same tokens)", "grey"),
             ("Z5", "second model\n(DA3-Base)", "grey")]
    w, gap = 1.95, 0.35
    for i, (g, b, colour) in enumerate(gates):
        x = 0.1 + i * (w + gap)
        fc, ec = PANEL[colour]
        lw = 3.2 if g == "Z1" else 2.0
        ax.add_patch(FancyBboxPatch((x, 0.45), w, 2.3, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc,
                                    ec=RED if g == "Z1" else ec, lw=lw))
        ax.text(x + w / 2, 2.6, g, ha="center", va="top", fontsize=20, fontweight="bold", color=HEAD[colour])
        ax.text(x + w / 2, 1.95, b, ha="center", va="top", fontsize=12, color=INK, linespacing=1.3)
        if i < len(gates) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, 1.62), (x + w + gap - 0.02, 1.62), arrowstyle="-|>",
                                         mutation_scale=16, color=INK, lw=1.4))
    ax.text(0.1, 0.02, "Rules frozen 2026-11-30 before any ZoomNest code or run (config SHA-256 e6506c9aacd6).",
            fontsize=11.5, color=MUTE)
    _save(fig, out, "s3_gate_ladder.png")


def fig_z1(out: Path) -> None:
    """Slide 4: Z1 result, pooled and per stratum."""
    a = json.loads((Z1 / "analysis.json").read_text(encoding="utf-8"))["results"]["da3-small"]["Z1"]
    est, (lo, hi), n = a["estimate"], a["ci"], a["n_scenes"]
    rows = [(f"All (Z1), {n} scenes", est, lo, hi, True),
            ("HiRoom 2×, 30 scenes", *HIROOM_2X, True),
            ("ETH3D 2×, 11 scenes", ETH3D_2X, None, None, False),
            ("ETH3D 5×, 11 scenes", ETH3D_5X, None, None, False)]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.axvspan(0.6, 0.90, color=PANEL["green"][0], zorder=0)
    ax.axvline(0.90, color=GREEN, lw=2, ls="--", zorder=1)
    ax.axvline(1.0, color=INK, lw=1.2, zorder=1)
    for i, (lab, e, l, h, ci) in enumerate(rows):
        y = len(rows) - 1 - i
        if ci:
            ax.plot([l, h], [y, y], color=RED, lw=3, solid_capstyle="round", zorder=2)
            ax.plot(e, y, "o", ms=12, color=RED, zorder=3)
            txt = f"{e:.2f} [{l:.2f}, {h:.2f}]" if i else f"{e:.3f} [{l:.3f}, {h:.3f}]"
        else:
            ax.plot(e, y, "o", ms=11, mfc="white", mec=RED, mew=2.2, zorder=3)
            txt = f"{e:.2f}"
        ax.text(1.80, y, txt, va="center", ha="right", fontsize=14, fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=14)
    ax.set_xlim(0.6, 1.82)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("fine-structure error, ZoomNest with GT cameras / released DA3")
    ax.text(0.75, len(rows) - 0.55, "PASS zone:\nwhole CI ≤ 0.90", ha="center", va="top", fontsize=12, color=GREEN)
    ax.text(1.005, -0.5, "no change", fontsize=11.5, color=MUTE)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(0.01, -0.05, "DA3-Small [official], +zoom protocol; 95% scene-bootstrap CIs (4,000 resamples). "
             "Hollow points: estimate only, the CI is not in the committed records.", fontsize=11, color=MUTE)
    _save(fig, out, "s4_z1_result.png")


def fig_diagnostic(out: Path) -> None:
    """Slide 5: no detail of its own, and the merge adds the error."""
    d = json.loads((Z1 / "diagnostic.json").read_text(encoding="utf-8"))["da3-small/zoomnest_gtcam"]["all"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.05, 1]})
    rows = [("level 2 on its own pixels\n(before any merge)", d["own_grid"]),
            ("after the merge\n(the frames Z1 scores)", d["frames"]),
            ("merge through the\nexact cameras", d["exactcam"])]
    for i, (lab, r) in enumerate(rows):
        y = len(rows) - 1 - i
        l, h = r["ci"]
        col = INK if i == 0 else RED
        a1.plot([l, min(h, 2.2)], [y, y], color=col, lw=3, solid_capstyle="round")
        a1.plot(r["ratio"], y, "o", ms=12, color=col)
        a1.text(2.28, y, f"{r['ratio']:.3f} [{l:.3f}, {h:.3f}]", va="center", fontsize=13)
    a1.axvline(1.0, color=INK, lw=1.2)
    a1.axvline(0.90, color=GREEN, lw=2, ls="--")
    a1.text(0.89, 2.45, "Z1 needed ≤ 0.90", ha="right", fontsize=12, color=GREEN)
    a1.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=13)
    a1.set_xlim(0.8, 3.15)
    a1.set_xticks([1.0, 1.5, 2.0])
    a1.set_ylim(-0.6, 2.7)
    a1.set_xlabel("error ratio vs level 1 on the same pixels")
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    a1.set_title("The second pass has no extra detail", fontsize=15, loc="left", fontweight="bold")

    cl = d["classes"]
    parts = [("border", "where the levels meet", RED), ("level2", "inside one level-2 view", BLUE),
             ("seam", "between two level-2 views", ORANGE)]
    tot = sum(cl[k]["contribution"] for k, _, _ in parts)
    pair_tot = sum(cl[k]["share"] for k, _, _ in parts) + cl["level1"]["share"]
    for y, mode in ((1, "contribution"), (0, "share")):
        x0 = 0.0
        for k, lab, col in parts:
            v = cl[k][mode] / (tot if mode == "contribution" else pair_tot)
            a2.barh(y, v, left=x0, color=col, height=0.5, edgecolor="white")
            if v > 0.06:
                a2.text(x0 + v / 2, y, f"{v * 100:.0f}%", ha="center", va="center", color="white", fontsize=14,
                        fontweight="bold")
            x0 += v
        if mode == "share":
            v = cl["level1"]["share"] / pair_tot
            a2.barh(y, v, left=x0, color=GREY, height=0.5, edgecolor="white")
            a2.text(x0 + v / 2, y, f"untouched {v * 100:.0f}%", ha="center", va="center", fontsize=12)
    a2.text(0.995, 0.36, "seams: 0.1%", ha="right", fontsize=11, color=MUTE)
    a2.set_yticks([1, 0], ["share of the\nextra error", "share of the\npixel pairs"], fontsize=13)
    a2.set_xlim(0, 1)
    a2.set_ylim(-0.5, 1.95)
    a2.set_xticks([])
    a2.spines["bottom"].set_visible(False)
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", length=0)
    hand = [Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
    a2.legend(hand, [lab for _, lab, _ in parts], loc="upper center", ncol=3, frameon=False, fontsize=11.5,
              bbox_to_anchor=(0.5, 1.02), handlelength=1.2, columnspacing=1.0)
    a2.set_title("The merge adds the error", fontsize=15, loc="left", fontweight="bold")
    fig.text(0.01, -0.04, "Post-hoc diagnostic (defined 2026-12-02 after seeing HiRoom; descriptive, no gate). "
             "DA3-Small, ZoomNest with GT cameras, 41 scenes; 95% scene-bootstrap CIs.", fontsize=11, color=MUTE)
    fig.tight_layout(w_pad=3)
    _save(fig, out, "s5_diagnostic.png")


def _frame(ax, x, y, s, content, padded, n=8):
    """One 504-px input as an n x n patch grid; `content` = side of the region inside it (fraction)."""
    ax.add_patch(Rectangle((x, y), s, s, fc="#111" if padded else PANEL["blue"][0], ec=INK, lw=1.2))
    c = s * content
    cx, cy = x + (s - c) / 2, y + (s - c) / 2
    ax.add_patch(Rectangle((cx, cy), c, c, fc="#6cb3e0", ec="none"))
    for i in range(1, n):
        ax.plot([x + i * s / n] * 2, [y, y + s], color="white", lw=0.6, alpha=0.7)
        ax.plot([x, x + s], [y + i * s / n] * 2, color="white", lw=0.6, alpha=0.7)


def fig_when_tokens(out: Path) -> None:
    """Slide 6 (or 5): more tokens helped only against a token-starved view."""
    fig, ax = plt.subplots(figsize=(13, 5.7))
    ax.set_xlim(0, 13)
    ax.set_ylim(-0.3, 5.4)
    ax.axis("off")
    s = 1.7
    # row 1: #4 D1
    ax.text(0.1, 5.35, "#4  D1 (HiRoom 2×)", fontsize=15, fontweight="bold", va="top")
    _frame(ax, 0.3, 3.15, s, 0.5, True)
    ax.text(0.3 + s / 2, 3.05, "zoomed view on a padded\ncanvas: ¼ of the patches", ha="center", va="top", fontsize=11.5)
    ax.add_patch(FancyArrowPatch((2.2, 4.0), (3.5, 4.0), arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.6))
    _frame(ax, 3.7, 3.15, s, 1.0, False)
    ax.text(3.7 + s / 2, 3.05, "second pass: the view\nfills the grid", ha="center", va="top", fontsize=11.5)
    ax.text(6.1, 4.25, "error −52%", fontsize=22, fontweight="bold", color=GREEN, va="center")
    ax.text(6.1, 3.65, "all of it from tokens (v3: real pixels −0.4% of the gain)", fontsize=12.5, va="center")
    # row 2: #5 ZoomNest
    ax.text(0.1, 2.45, "#5  ZoomNest (HiRoom 2×, ETH3D 2× / 5×)", fontsize=15, fontweight="bold", va="top")
    _frame(ax, 0.3, 0.35, s, 1.0, False)
    ax.add_patch(Rectangle((0.3 + s * 0.3, 0.35 + s * 0.3), s * 0.4, s * 0.4, fc="none", ec=RED, lw=2.2))
    ax.text(0.3 + s / 2, 0.25, "normal full frame", ha="center", va="top", fontsize=11.5)
    ax.add_patch(FancyArrowPatch((2.2, 1.2), (3.5, 1.2), arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.6))
    _frame(ax, 3.7, 0.35, s, 1.0, False, n=16)
    ax.text(3.7 + s / 2, 0.25, "second pass: the region at the\nzoom's resolution, real pixels", ha="center", va="top",
            fontsize=11.5)
    ax.text(6.1, 1.45, "no change: 1.005 [0.958, 1.063]", fontsize=22, fontweight="bold", color=RED, va="center")
    ax.text(6.1, 0.85, "level 2 on its own pixels vs level 1 (post-hoc diagnostic)", fontsize=12.5, va="center")
    _save(fig, out, "s6_when_tokens_help.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "figures" / "zoomnest" / "slides")
    a = ap.parse_args()
    for f in (fig_tokens, fig_pipeline, fig_gates, fig_z1, fig_diagnostic, fig_when_tokens):
        f(a.out)


if __name__ == "__main__":
    main()
