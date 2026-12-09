"""Pre-registered gate logic shared by #8 (ray_lora) and #9 (zoom_tto): the same rules as #5 / #6 / #7.

Values come as tables {cluster key: value}, one per arm, where a cluster key is a tuple whose first element is the
stratum (dataset or synthetic source) and the last element identifies the scene. Confidence intervals: scene-cluster
bootstrap, stratified by the first key element, paired across arms (scripts/zoomnest_eval.py `_boot`, unchanged
algorithm). Decisions are three-way: PASS / INCONCLUSIVE / FAIL.

A gate config (YAML) looks like
    gates:
      a: {test: real, reference: wide, metric: grad, stat: ratio, rule: ratio_at_most, threshold: 0.95}
      c: {order: [real, virtual, wide], metric: grad}
      ...
Rules: ratio_at_most / at_most (CI upper bound <= threshold), below (CI upper bound < threshold),
at_least (CI lower bound >= threshold). A gate with `order` holds when the point estimates are strictly increasing.
The overall decision: PASS iff every gate passes; FAIL if any gate FAILs or an order does not hold; else INCONCLUSIVE.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def boot(tab_t: dict, tab_r: dict, stat, n: int, seed: int, level: float):
    """(estimate, lo, hi, n_clusters) of stat(test values, reference values) over the clusters both tables have."""
    keys = [k for k in tab_t if np.isfinite(tab_t.get(k, np.nan)) and np.isfinite(tab_r.get(k, np.nan))]
    if len(keys) < 2:
        return float("nan"), float("nan"), float("nan"), len(keys)
    t = np.array([tab_t[k] for k in keys])
    r = np.array([tab_r[k] for k in keys])
    est = stat(t, r)
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k[0]].append(i)
    vals = []
    for _ in range(int(n)):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups.values()])
        vals.append(stat(t[idx], r[idx]))
    a = (1.0 - level) / 2.0
    return float(est), float(np.nanquantile(vals, a)), float(np.nanquantile(vals, 1 - a)), len(keys)


def decide(lo: float, hi: float, rule: str, thr: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n.a."
    if rule == "below":
        return "PASS" if hi < thr else ("FAIL" if lo > thr else "INCONCLUSIVE")
    if rule in ("at_most", "ratio_at_most"):
        return "PASS" if hi <= thr else ("FAIL" if lo > thr else "INCONCLUSIVE")
    if rule == "at_least":
        return "PASS" if lo >= thr else ("FAIL" if hi < thr else "INCONCLUSIVE")
    raise ValueError(f"unknown rule {rule!r}")


STATS = {"ratio": lambda a, b: float(np.mean(a) / np.mean(b)), "diff": lambda a, b: float(np.mean(a - b))}


def evaluate(tables, gates: dict, n_boot: int = 4000, seed: int = 0, level: float = 0.95) -> dict:
    """tables(arm, metric) -> {cluster key: value}. Returns {gate: result, ..., "decision": ...}."""
    out, ok, failed = {}, True, False
    for name, g in gates.items():
        if not isinstance(g, dict):
            continue                                    # e.g. a "decision" text
        if "order" in g:
            arms, metric = list(g["order"]), g.get("metric", "grad")
            means = {a: float(np.mean(list(tables(a, metric).values()) or [np.nan])) for a in arms}
            vals = [means[a] for a in arms]
            holds = bool(all(np.isfinite(vals)) and all(x < y for x, y in zip(vals, vals[1:])))
            out[name] = {"order": arms, "metric": metric, "means": means, "holds": holds,
                         "decision": "PASS" if holds else "FAIL"}
            ok &= holds
            failed |= not holds
            continue
        est, lo, hi, n = boot(tables(g["test"], g["metric"]), tables(g["reference"], g["metric"]), STATS[g["stat"]],
                              n_boot, seed, level)
        thr = float(g.get("threshold", g.get("margin")))
        dec = decide(lo, hi, g["rule"], thr)
        out[name] = {"test": g["test"], "reference": g["reference"], "metric": g["metric"], "stat": g["stat"],
                     "estimate": est, "ci": [lo, hi], "clusters": n, "rule": g["rule"], "threshold": thr,
                     "decision": dec}
        ok &= dec == "PASS"
        failed |= dec == "FAIL"
    out["decision"] = "PASS" if ok else ("FAIL" if failed else "INCONCLUSIVE")
    return out


def markdown(res: dict) -> list:
    lines = ["| Gate | Test vs reference | Estimate [CI] | Rule | Decision |", "|---|---|---|---|---|"]
    for k, r in res.items():
        if not isinstance(r, dict) or "decision" not in r:
            continue
        if "order" in r:
            m = ", ".join(f"{a} {r['means'][a]:.4g}" for a in r["order"])
            lines.append(f"| {k} | order {' < '.join(r['order'])} ({r['metric']}) | {m} | point estimates | "
                         f"**{'holds' if r['holds'] else 'does not hold'}** |")
        else:
            lines.append(f"| {k} | {r['test']} vs {r['reference']}, {r['metric']} {r['stat']} | {r['estimate']:.4g} "
                         f"[{r['ci'][0]:.4g}, {r['ci'][1]:.4g}] (n={r['clusters']}) | {r['rule']} {r['threshold']:g} | "
                         f"**{r['decision']}** |")
    return lines


__all__ = ["STATS", "boot", "decide", "evaluate", "markdown"]
