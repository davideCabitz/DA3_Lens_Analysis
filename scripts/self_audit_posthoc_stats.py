"""Post-hoc paired statistics of a Self-Audit run (enhancement #1), from the committed result records.

NOT pre-registered: the Self-Audit gates (report §3) are point thresholds without a statistical plan.
This script adds, after the results were seen, the scene-level tests used for #2 / #3, so the gate
numbers can be read with their uncertainty. Report its output as post-hoc / exploratory.

* Unit = scene; every variant is paired with the camera head (API default) on the same scenes.
* Estimate = mean paired difference in points; pooled = equal weight per dataset (da3.lora_stats).
* CI = 95% percentile scene bootstrap (stratified by dataset when pooled), 10k resamples, seed 0.
* Test = two-sided paired sign-flip test (exact up to 16 scenes, else 100k Monte Carlo flips, seed 0);
  Holm over the datasets of one variant x metric.
* Failure detection: AUROC of the audit score vs DA3's depth confidence, scene-cluster bootstrap of
  the difference (2k resamples, seed 0).
* Optional A/A: per-scene F1 of the head against another record of the same weights and scenes.

Reads only JSON / CSV, no model compute.
Usage:
  python scripts/self_audit_posthoc_stats.py --tag sa_da3-small_hiroom-7scenes-dtu64 \
      --per-view reports/figures/self_audit/full_da3-small/per_view.csv \
      --out reports/figures/self_audit/full_da3-small/posthoc_stats
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from da3.lora_stats import bootstrap_ci, diff_stat, holm, sign_flip_p

DATASETS = ["hiroom", "7scenes", "dtu64"]
VARIANTS = {"ray_official": "baseline", "ray_dlt": "baseline", "audit_fuse": "self_audit",
            "audit_select": "self_audit", "oracle_select": "self_audit"}
METRICS = [("AUC@3", "pose", "auc03"), ("AUC@30", "pose", "auc30"), ("F1", "recon_unposed", "fscore")]


def two_sided_p(d, groups=None):
    lo = sign_flip_p(d, groups, alternative="less")
    hi = sign_flip_p(d, groups, alternative="greater")
    return float(min(1.0, 2 * min(lo, hi)))


def paired(head, var, ds, mode, key):
    k = f"{ds}_{mode}"
    if k not in head or k not in var:
        return None
    scenes = sorted(s for s in head[k] if s != "mean")
    A = np.array([100 * head[k][s][key] for s in scenes])
    B = np.array([100 * var[k][s][key] for s in scenes])
    return A, B


def sec6_tests(root: Path, tag: str) -> list[dict]:
    head = json.load(open(root / "baseline" / f"{tag}.json"))["sec6_per_scene"]
    rows = []
    for var, folder in VARIANTS.items():
        f = root / folder / f"{tag}__{var}.json"
        if not f.exists():
            continue
        rec = json.load(open(f))["sec6_per_scene"]
        for name, mode, key in METRICS:
            per, all_A, all_B, groups = {}, [], [], []
            for ds in DATASETS:
                ab = paired(head, rec, ds, mode, key)
                if ab is None:
                    continue
                A, B = ab
                g = np.zeros(len(A))
                est, lo, hi = bootstrap_ci(diff_stat, {"A": A, "B": B}, g)
                d = B - A
                per[ds] = {"n": len(d), "mean": est, "ci": [lo, hi], "p": two_sided_p(d),
                           "better": float((d > 0).mean()), "worse": float((d < 0).mean())}
                all_A.append(A); all_B.append(B); groups += [ds] * len(A)
            if not per:
                continue
            adj = holm({ds: v["p"] for ds, v in per.items()}, alpha=0.05)
            for ds in per:
                per[ds]["p_holm"] = adj[ds][0]
            A, B, g = np.concatenate(all_A), np.concatenate(all_B), np.array(groups)
            est, lo, hi = bootstrap_ci(diff_stat, {"A": A, "B": B}, g)
            rows.append({"variant": var, "metric": name, "pooled": {"mean": est, "ci": [lo, hi],
                         "p": two_sided_p(B - A, g), "datasets": list(per)}, "per_dataset": per})
    return rows


def auroc(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks of ties
        m = s == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def detection_tests(per_view: Path, thresholds=(5.0, 15.0), n_boot=2000, seed=0) -> list[dict]:
    rows = list(csv.DictReader(open(per_view)))
    out = []
    for ds in DATASETS + ["all"]:
        sub = [r for r in rows if ds == "all" or r["data"] == ds]
        if not sub:
            continue
        scenes = sorted({(r["data"], r["scene"]) for r in sub})
        idx = {s: [] for s in scenes}
        for i, r in enumerate(sub):
            idx[(r["data"], r["scene"])].append(i)
        audit = np.array([float(r["audit_score_deg"]) for r in sub])
        conf = np.array([float(r["baseline_score"]) for r in sub])
        for col, label in [("rot_err_head", "rotation error"), ("err_head", "max(RRA, RTA)")]:
            err = np.array([float(r[col]) for r in sub])
            for t in thresholds:
                y = err > t
                a, b = auroc(y, audit), auroc(y, conf)
                rng = np.random.default_rng(seed)
                diffs = []
                for _ in range(n_boot):
                    pick = rng.integers(0, len(scenes), len(scenes))
                    ii = np.concatenate([idx[scenes[j]] for j in pick])
                    diffs.append(auroc(y[ii], audit[ii]) - auroc(y[ii], conf[ii]))
                diffs = np.array(diffs)
                diffs = diffs[np.isfinite(diffs)]
                ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if len(diffs) > 100 else [np.nan, np.nan]
                out.append({"dataset": ds, "error": label, "threshold_deg": t, "views": len(y), "positives": int(y.sum()),
                            "scenes": len(scenes),
                            "scenes_with_positives": len({sub[i]["scene"] for i in np.flatnonzero(y)}),
                            "auroc_conf": b, "auroc_audit": a, "diff": a - b, "ci": ci})
    return out


def aa_test(root: Path, tag: str, other: Path) -> dict:
    a = json.load(open(root / "baseline" / f"{tag}.json"))["sec6_per_scene"]
    b = json.load(open(other))["sec6_per_scene"]
    res = {}
    for ds in ["hiroom", "7scenes"]:
        k = f"{ds}_recon_unposed"
        if k in a and k in b:
            sc = sorted(s for s in a[k] if s != "mean" and s in b[k])
            d = np.array([100 * (a[k][s]["fscore"] - b[k][s]["fscore"]) for s in sc])
            res[ds] = {"n": len(d), "max_abs": float(np.abs(d).max()), "mean": float(d.mean()), "sd": float(d.std(ddof=1))}
    return res


def fmt(x, nd=2, sign=True):
    return "–" if x is None or not np.isfinite(x) else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def to_markdown(tag, sec6, det, aa) -> str:
    L = [f"# Self-Audit post-hoc statistics · `{tag}`", "",
         "**Post-hoc, not pre-registered** (computed after the results were seen; read as exploratory).",
         "Unit = scene, paired with the camera head (API default). Differences in points; 95% scene-bootstrap CI;",
         "two-sided sign-flip p; Holm across datasets. Pooled = equal weight per dataset.", "",
         "## Sec. 6: variant − camera head", "",
         "| Variant | Metric | Pooled [95% CI] | p | " + " | ".join(f"{d} mean [CI] (p Holm)" for d in DATASETS) + " |",
         "|---|---|---|---|" + "---|" * len(DATASETS)]
    for r in sec6:
        cells = []
        for ds in DATASETS:
            v = r["per_dataset"].get(ds)
            cells.append("–" if v is None else
                         f"{fmt(v['mean'])} [{fmt(v['ci'][0])}, {fmt(v['ci'][1])}] ({v['p_holm']:.3f}); "
                         f"better {v['better']:.0%} / worse {v['worse']:.0%} of {v['n']}")
        P = r["pooled"]
        L.append(f"| {r['variant']} | {r['metric']} | {fmt(P['mean'])} [{fmt(P['ci'][0])}, {fmt(P['ci'][1])}] | "
                 f"{P['p']:.4f} | " + " | ".join(cells) + " |")
    L += ["", "## Failure detection: AUROC, Self-Audit score − DA3 depth confidence", "",
          "| Dataset | Error | > deg | positives / views (scenes with positives) | DA3 conf | Self-Audit | diff [95% CI] |",
          "|---|---|---|---|---|---|---|"]
    for r in det:
        L.append(f"| {r['dataset']} | {r['error']} | {r['threshold_deg']:g} | {r['positives']} / {r['views']} "
                 f"({r['scenes_with_positives']}) | {fmt(r['auroc_conf'], 3, False)} | {fmt(r['auroc_audit'], 3, False)} | "
                 f"{fmt(r['diff'], 3)} [{fmt(r['ci'][0], 3)}, {fmt(r['ci'][1], 3)}] |")
    if aa:
        L += ["", "## A/A: camera-head F1, this run − other record (points)", "",
              "| Dataset | scenes | max abs | mean | sd |", "|---|---|---|---|---|"]
        for ds, v in aa.items():
            L.append(f"| {ds} | {v['n']} | {v['max_abs']:.3f} | {v['mean']:+.3f} | {v['sd']:.3f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="experiments/results")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--per-view", required=True, help="per_view.csv written by self_audit_eval.py")
    ap.add_argument("--aa-record", default=None, help="optional second head record (same weights, scenes) for A/A")
    ap.add_argument("--out", required=True, help="output path without extension (.md and .json are written)")
    a = ap.parse_args()
    root = Path(a.results_root)
    sec6 = sec6_tests(root, a.tag)
    det = detection_tests(Path(a.per_view))
    aa = aa_test(root, a.tag, Path(a.aa_record)) if a.aa_record else {}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = to_markdown(a.tag, sec6, det, aa)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    json.dump({"tag": a.tag, "posthoc": True, "sec6": sec6, "failure_detection": det, "aa": aa},
              open(out.with_suffix(".json"), "w"), indent=1, default=float)
    print(md.encode("ascii", "replace").decode())  # Windows consoles cannot print "−"; the .md file is UTF-8


if __name__ == "__main__":
    main()
