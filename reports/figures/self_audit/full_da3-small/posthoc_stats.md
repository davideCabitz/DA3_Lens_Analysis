# Self-Audit post-hoc statistics · `sa_da3-small_hiroom-7scenes-dtu64`

**Post-hoc, not pre-registered** (computed after the results were seen; read as exploratory).
Unit = scene, paired with the camera head (API default). Differences in points; 95% scene-bootstrap CI;
two-sided sign-flip p; Holm across datasets. Pooled = equal weight per dataset.

## Sec. 6: variant − camera head

| Variant | Metric | Pooled [95% CI] | p | hiroom mean [CI] (p Holm) | 7scenes mean [CI] (p Holm) | dtu64 mean [CI] (p Holm) |
|---|---|---|---|---|---|---|
| ray_official | AUC@3 | -0.77 [-1.96, +0.38] | 0.2922 | +0.34 [-0.71, +1.48] (0.656); better 43% / worse 50% of 30 | +1.24 [-0.22, +3.05] (0.656); better 57% / worse 43% of 7 | -3.90 [-6.93, -1.25] (0.062); better 23% / worse 77% of 13 |
| ray_official | AUC@30 | +0.22 [-0.21, +0.67] | 0.4186 | +1.35 [+0.35, +2.44] (0.031); better 70% / worse 27% of 30 | +0.30 [-0.34, +0.95] (0.438); better 57% / worse 43% of 7 | -1.00 [-1.53, -0.50] (0.012); better 15% / worse 85% of 13 |
| ray_official | F1 | +0.71 [-0.85, +2.41] | 0.4318 | +0.43 [-1.91, +2.74] (1.000); better 63% / worse 37% of 30 | +0.98 [-0.94, +3.51] (1.000); better 57% / worse 43% of 7 | – |
| ray_dlt | AUC@3 | -10.61 [-12.94, -8.52] | 0.0000 | -3.56 [-4.89, -2.30] (0.000); better 10% / worse 83% of 30 | -2.39 [-7.07, +0.81] (0.406); better 43% / worse 57% of 7 | -25.88 [-30.82, -20.84] (0.000); better 0% / worse 100% of 13 |
| ray_dlt | AUC@30 | -4.95 [-5.76, -4.19] | 0.0000 | -3.00 [-4.82, -1.40] (0.002); better 27% / worse 73% of 30 | -0.55 [-1.58, +0.39] (0.375); better 43% / worse 57% of 7 | -11.30 [-12.49, -9.98] (0.001); better 0% / worse 100% of 13 |
| audit_fuse | AUC@3 | +0.55 [-0.17, +1.25] | 0.1801 | +1.18 [+0.36, +2.09] (0.021); better 77% / worse 23% of 30 | +1.21 [+0.34, +2.31] (0.094); better 86% / worse 14% of 7 | -0.75 [-2.44, +0.79] (0.415); better 38% / worse 62% of 13 |
| audit_fuse | AUC@30 | +0.43 [+0.22, +0.64] | 0.0011 | +1.11 [+0.67, +1.56] (0.000); better 80% / worse 17% of 30 | +0.36 [+0.01, +0.73] (0.343); better 57% / worse 43% of 7 | -0.19 [-0.43, +0.05] (0.343); better 46% / worse 54% of 13 |
| audit_fuse | F1 | +0.44 [-0.59, +1.57] | 0.4717 | +0.26 [-0.79, +1.25] (1.000); better 70% / worse 30% of 30 | +0.62 [-1.19, +2.63] (1.000); better 57% / worse 43% of 7 | – |
| audit_select | AUC@3 | -0.91 [-2.02, +0.08] | 0.1659 | +0.74 [-0.21, +1.77] (0.343); better 57% / worse 37% of 30 | +0.31 [-0.77, +1.56] (0.719); better 57% / worse 43% of 7 | -3.78 [-6.72, -1.20] (0.045); better 23% / worse 77% of 13 |
| audit_select | AUC@30 | -0.10 [-0.45, +0.24] | 0.6322 | +0.76 [-0.02, +1.50] (0.129); better 73% / worse 27% of 30 | -0.10 [-0.57, +0.40] (0.734); better 43% / worse 57% of 7 | -0.96 [-1.47, -0.46] (0.010); better 15% / worse 85% of 13 |
| audit_select | F1 | +0.69 [-0.40, +1.91] | 0.2861 | +0.85 [-0.68, +2.27] (0.557); better 57% / worse 43% of 30 | +0.52 [-0.79, +2.56] (0.891); better 43% / worse 57% of 7 | – |
| oracle_select | AUC@3 | +2.08 [+1.28, +2.91] | 0.0000 | +1.55 [+0.64, +2.60] (0.004); better 60% / worse 23% of 30 | +2.33 [+0.55, +4.36] (0.109); better 71% / worse 29% of 7 | +2.36 [+1.26, +3.42] (0.004); better 92% / worse 8% of 13 |
| oracle_select | AUC@30 | +1.24 [+0.87, +1.65] | 0.0000 | +2.39 [+1.45, +3.46] (0.000); better 87% / worse 10% of 30 | +0.96 [+0.43, +1.51] (0.031); better 86% / worse 14% of 7 | +0.37 [+0.20, +0.54] (0.004); better 92% / worse 8% of 13 |

## Failure detection: AUROC, Self-Audit score − DA3 depth confidence

| Dataset | Error | > deg | positives / views (scenes with positives) | DA3 conf | Self-Audit | diff [95% CI] |
|---|---|---|---|---|---|---|
| hiroom | rotation error | 5 | 40 / 400 (12) | 0.898 | 0.846 | -0.051 [-0.118, +0.027] |
| hiroom | rotation error | 15 | 2 / 400 (2) | 0.883 | 0.868 | -0.015 [-0.103, +0.087] |
| hiroom | max(RRA, RTA) | 5 | 243 / 400 (29) | 0.724 | 0.649 | -0.075 [-0.155, +0.010] |
| hiroom | max(RRA, RTA) | 15 | 18 / 400 (8) | 0.773 | 0.694 | -0.079 [-0.182, +0.047] |
| 7scenes | rotation error | 5 | 51 / 700 (4) | 0.794 | 0.836 | +0.042 [-0.080, +0.114] |
| 7scenes | rotation error | 15 | 0 / 700 (0) | – | – | – [–, –] |
| 7scenes | max(RRA, RTA) | 5 | 322 / 700 (6) | 0.718 | 0.625 | -0.093 [-0.296, +0.081] |
| 7scenes | max(RRA, RTA) | 15 | 21 / 700 (1) | 0.990 | 0.711 | -0.279 [-0.422, -0.113] |
| dtu64 | rotation error | 5 | 5 / 727 (5) | 0.663 | 0.836 | +0.173 [+0.023, +0.358] |
| dtu64 | rotation error | 15 | 0 / 727 (0) | – | – | – [–, –] |
| dtu64 | max(RRA, RTA) | 5 | 22 / 727 (8) | 0.748 | 0.744 | -0.004 [-0.101, +0.095] |
| dtu64 | max(RRA, RTA) | 15 | 0 / 727 (0) | – | – | – [–, –] |
| all | rotation error | 5 | 96 / 1827 (21) | 0.805 | 0.762 | -0.042 [-0.118, +0.037] |
| all | rotation error | 15 | 2 / 1827 (2) | 0.936 | 0.971 | +0.035 [-0.019, +0.112] |
| all | max(RRA, RTA) | 5 | 587 / 1827 (43) | 0.660 | 0.547 | -0.113 [-0.244, +0.014] |
| all | max(RRA, RTA) | 15 | 39 / 1827 (9) | 0.889 | 0.612 | -0.277 [-0.429, +0.048] |
