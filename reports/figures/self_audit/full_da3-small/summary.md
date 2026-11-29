# Self-Audit results · official:da3-small · baseline run `sa_da3-small_hiroom-7scenes-dtu64`

## B. Paper protocol (Sec. 6): only the cameras differ, depth is identical

#### da3-small · datasets 7scenes, dtu64, hiroom · scenes all · ≤ 100 frames
Differences in brackets are relative to the original DA3 (API default: camera-head poses). ▲ better, ▼ worse.

| Model | Enhancement | Variant | 7Scenes AUC@3 | 7Scenes AUC@30 | 7Scenes F1 w/o p. | DTU-64 AUC@3 | DTU-64 AUC@30 | HiRoom AUC@3 | HiRoom AUC@30 | HiRoom F1 w/o p. |
|---|---|---|---|---|---|---|---|---|---|---|
| da3-small | baseline | head | 14.6 | 78.2 | 38.9 | 30.8 | 91.2 | 9.7 | 75.2 | 18.3 |
| da3-small | baseline | ray_dlt | 12.2 (−2.4 ▼) | 77.7 (−0.6 ▼) | – | 4.9 (−25.9 ▼) | 79.9 (−11.3 ▼) | 6.1 (−3.6 ▼) | 72.2 (−3.0 ▼) | – |
| da3-small | baseline | ray_official | 15.8 (+1.2 ▲) | 78.5 (+0.3 ▲) | 39.9 (+1.0 ▲) | 26.9 (−3.9 ▼) | 90.2 (−1.0 ▼) | 10.0 (+0.3 ▲) | 76.6 (+1.4 ▲) | 18.7 (+0.4 ▲) |
| da3-small | self_audit | audit_fuse | 15.8 (+1.2 ▲) | 78.6 (+0.4 ▲) | 39.5 (+0.6 ▲) | 30.1 (−0.8 ▼) | 91.0 (−0.2 ▼) | 10.8 (+1.2 ▲) | 76.3 (+1.1 ▲) | 18.6 (+0.3 ▲) |
| da3-small | self_audit | audit_select | 14.9 (+0.3 ▲) | 78.1 (−0.1 ▼) | 39.4 (+0.5 ▲) | 27.0 (−3.8 ▼) | 90.2 (−1.0 ▼) | 10.4 (+0.7 ▲) | 76.0 (+0.8 ▲) | 19.2 (+0.9 ▲) |
| da3-small | self_audit | oracle_select | 16.9 (+2.3 ▲) | 79.2 (+1.0 ▲) | – | 33.2 (+2.4 ▲) | 91.5 (+0.4 ▲) | 11.2 (+1.6 ▲) | 77.6 (+2.4 ▲) | – |

## A. Failure detection (per view)

| Model | Variant | Dataset | views | AUROC>15° | AUROC>5° | Spearman | AURC (deg) | gross failures |
|---|---|---|---|---|---|---|---|---|
| da3-small | audit_metrics | 7Scenes · DA3 confidence (original) | 700.000 | – | 0.794 | 0.466 | 4.304 | 0.000 |
| da3-small | audit_metrics | 7Scenes · Self-Audit | 700.000 | – | 0.836 | 0.293 | 4.843 | – |
| da3-small | audit_metrics | 7Scenes · Self-Audit w/o E_c residual | 700.000 | – | 0.797 | 0.295 | 4.718 | – |
| da3-small | audit_metrics | 7Scenes · oracle (sorted by true error) | 700.000 | – | – | – | 3.350 | – |
| da3-small | audit_metrics | DTU-64 · DA3 confidence (original) | 727.000 | – | 0.663 | 0.256 | 2.596 | 0.000 |
| da3-small | audit_metrics | DTU-64 · Self-Audit | 727.000 | – | 0.836 | 0.325 | 2.561 | – |
| da3-small | audit_metrics | DTU-64 · Self-Audit w/o E_c residual | 727.000 | – | 0.829 | 0.314 | 2.565 | – |
| da3-small | audit_metrics | DTU-64 · oracle (sorted by true error) | 727.000 | – | – | – | 2.135 | – |
| da3-small | audit_metrics | HiRoom · DA3 confidence (original) | 400.000 | 0.883 | 0.898 | 0.474 | 5.294 | 2.000 |
| da3-small | audit_metrics | HiRoom · Self-Audit | 400.000 | 0.868 | 0.846 | 0.314 | 5.838 | – |
| da3-small | audit_metrics | HiRoom · Self-Audit w/o E_c residual | 400.000 | 0.798 | 0.843 | 0.305 | 5.862 | – |
| da3-small | audit_metrics | HiRoom · oracle (sorted by true error) | 400.000 | – | – | – | 4.048 | – |
| da3-small | audit_metrics | All · DA3 confidence (original) | 1827.000 | 0.936 | 0.805 | 0.305 | 3.800 | 2.000 |
| da3-small | audit_metrics | All · Self-Audit | 1827.000 | 0.971 | 0.762 | 0.109 | 4.303 | – |
| da3-small | audit_metrics | All · Self-Audit w/o E_c residual | 1827.000 | 0.944 | 0.744 | 0.122 | 4.245 | – |
| da3-small | audit_metrics | All · oracle (sorted by true error) | 1827.000 | – | – | – | 2.725 | – |

## B'. Pose source (our metric code, per dataset)

| Model | Variant | Dataset | scenes | AUC@3 | AUC@30 | views using ray pose (%) |
|---|---|---|---|---|---|---|
| da3-small | audit_metrics | 7Scenes · camera head (original, API default) | 7.000 | 14.583 | 78.220 | – |
| da3-small | audit_metrics | 7Scenes · ray map, official RANSAC (original option) | 7.000 | 15.827 | 78.520 | – |
| da3-small | audit_metrics | 7Scenes · ray map, our DLT | 7.000 | 12.190 | 77.667 | – |
| da3-small | audit_metrics | 7Scenes · Self-Audit per-view choice | 7.000 | 14.894 | 78.124 | 36.429 |
| da3-small | audit_metrics | 7Scenes · Self-Audit per-view fusion | 7.000 | 15.801 | 78.585 | – |
| da3-small | audit_metrics | 7Scenes · oracle per-view choice (uses GT) | 7.000 | 16.914 | 79.184 | – |
| da3-small | audit_metrics | DTU-64 · camera head (original, API default) | 13.000 | 30.806 | 91.165 | – |
| da3-small | audit_metrics | DTU-64 · ray map, official RANSAC (original option) | 13.000 | 26.904 | 90.164 | – |
| da3-small | audit_metrics | DTU-64 · ray map, our DLT | 13.000 | 4.923 | 79.865 | – |
| da3-small | audit_metrics | DTU-64 · Self-Audit per-view choice | 13.000 | 27.027 | 90.207 | 65.049 |
| da3-small | audit_metrics | DTU-64 · Self-Audit per-view fusion | 13.000 | 30.052 | 90.977 | – |
| da3-small | audit_metrics | DTU-64 · oracle per-view choice (uses GT) | 13.000 | 33.165 | 91.531 | – |
| da3-small | audit_metrics | HiRoom · camera head (original, API default) | 30.000 | 9.666 | 75.214 | – |
| da3-small | audit_metrics | HiRoom · ray map, official RANSAC (original option) | 30.000 | 10.005 | 76.568 | – |
| da3-small | audit_metrics | HiRoom · ray map, our DLT | 30.000 | 6.107 | 72.211 | – |
| da3-small | audit_metrics | HiRoom · Self-Audit per-view choice | 30.000 | 10.403 | 75.972 | 70.540 |
| da3-small | audit_metrics | HiRoom · Self-Audit per-view fusion | 30.000 | 10.850 | 76.327 | – |
| da3-small | audit_metrics | HiRoom · oracle per-view choice (uses GT) | 30.000 | 11.219 | 77.607 | – |
| da3-small | audit_metrics | All · camera head (original, API default) | 50.000 | 15.851 | 79.782 | – |
| da3-small | audit_metrics | All · ray map, official RANSAC (original option) | 50.000 | 15.214 | 80.376 | – |
| da3-small | audit_metrics | All · ray map, our DLT | 50.000 | 6.650 | 74.965 | – |
| da3-small | audit_metrics | All · Self-Audit per-view choice | 50.000 | 15.354 | 79.975 | 64.337 |
| da3-small | audit_metrics | All · Self-Audit per-view fusion | 50.000 | 16.535 | 80.452 | – |
| da3-small | audit_metrics | All · oracle per-view choice (uses GT) | 50.000 | 17.722 | 81.448 | – |

## C. Depth uncertainty (log-depth intervals)

| Model | Variant | Dataset | scenes | coverage@50% | |error|@50% | coverage@90% | |error|@90% | NLL | AUSE (rel.) |
|---|---|---|---|---|---|---|---|---|---|
| da3-small | audit_metrics | 7Scenes · DA3 confidence + GT calibration from other datasets | 7.000 | 0.503 | 0.040 | 0.812 | 0.088 | 0.162 | – |
| da3-small | audit_metrics | 7Scenes · Self-Audit triple collocation (no GT) | 7.000 | 0.343 | 0.157 | 0.659 | 0.241 | 3.751 | – |
| da3-small | audit_metrics | 7Scenes · upper bound: per-scene GT fit | 7.000 | 0.665 | 0.165 | 0.907 | 0.020 | -0.782 | – |
| da3-small | audit_metrics | 7Scenes · AUSE of DA3 confidence (same for all) | 7.000 | – | – | – | – | – | 0.347 |
| da3-small | audit_metrics | HiRoom · DA3 confidence + GT calibration from other datasets | 30.000 | 0.811 | 0.311 | 0.967 | 0.067 | -1.090 | – |
| da3-small | audit_metrics | HiRoom · Self-Audit triple collocation (no GT) | 30.000 | 0.466 | 0.125 | 0.791 | 0.123 | -0.299 | – |
| da3-small | audit_metrics | HiRoom · upper bound: per-scene GT fit | 30.000 | 0.521 | 0.063 | 0.868 | 0.035 | -0.890 | – |
| da3-small | audit_metrics | HiRoom · AUSE of DA3 confidence (same for all) | 30.000 | – | – | – | – | – | 0.373 |
| da3-small | audit_metrics | All · DA3 confidence + GT calibration from other datasets | 37.000 | 0.752 | 0.259 | 0.938 | 0.071 | -0.853 | – |
| da3-small | audit_metrics | All · Self-Audit triple collocation (no GT) | 37.000 | 0.443 | 0.131 | 0.766 | 0.146 | 0.467 | – |
| da3-small | audit_metrics | All · upper bound: per-scene GT fit | 37.000 | 0.548 | 0.082 | 0.876 | 0.032 | -0.870 | – |
| da3-small | audit_metrics | All · AUSE of DA3 confidence (same for all) | 37.000 | – | – | – | – | – | 0.368 |

## Single signals (pooled)

| Model | Variant | Dataset | Spearman | AUROC>15° | AUROC>5° | available (%) |
|---|---|---|---|---|---|---|
| da3-small | audit_metrics | gap_rot_deg | 0.337 | 1.000 | 0.820 | 100.000 |
| da3-small | audit_metrics | gap_center | 0.400 | 0.970 | 0.831 | 100.000 |
| da3-small | audit_metrics | gap_focal | 0.123 | 0.554 | 0.665 | 100.000 |
| da3-small | audit_metrics | origin_spread | 0.564 | 0.888 | 0.876 | 100.000 |
| da3-small | audit_metrics | pinhole_resid_deg | 0.396 | 0.991 | 0.847 | 100.000 |
| da3-small | audit_metrics | neg_logconf_depth_mean | 0.305 | 0.936 | 0.805 | 100.000 |
| da3-small | audit_metrics | neg_logconf_depth_p10 | -0.053 | 0.724 | 0.618 | 100.000 |
| da3-small | audit_metrics | neg_logconf_ray_mean | 0.233 | 0.964 | 0.838 | 100.000 |
| da3-small | audit_metrics | reproj_disagree | 0.373 | 0.991 | 0.795 | 99.945 |
| da3-small | audit_metrics | ec_depth_change | 0.350 | 0.950 | 0.797 | 100.000 |
| da3-small | audit_metrics | ec_rot_change_deg | 0.158 | 1.000 | 0.713 | 100.000 |
| da3-small | audit_metrics | ec_ray_change_deg | 0.394 | 1.000 | 0.871 | 100.000 |

## Go/no-go gates (report §4.2)

| Model | Variant | Dataset | result | value | criterion |
|---|---|---|---|---|---|
| da3-small | audit_metrics | G1 detector signals | n.a. | 1/1 datasets; 7Scenes: no gross failures; DTU-64: no gross failures; HiRoom: gap_rot_deg ρ=0.54 AUROC=1.00, pinhole_resid_deg ρ=0.51 AUROC=0.96 | Spearman(head–ray gap or pinhole residual, rotation error) ≥ 0.3 and AUROC(>15°) ≥ 0.7 on ≥ 2 datasets |
| da3-small | audit_metrics | G2 pose-source choice | PASS | 2/3 datasets; 7Scenes: best single 15.8, fused 15.8, oracle 16.9; DTU-64: best single 30.8, fused 30.1, oracle 33.2; HiRoom: best single 10.0, fused 10.8, oracle 11.2 | oracle − better single source ≥ 2 AUC@3, or fusion ≥ +0.5 AUC@3, on a majority of datasets |
| da3-small | audit_metrics | G3 GT-free calibration (F2) | FAIL | 55% of 236 confidence bins within [0.7, 1.4] (HiRoom); median ratio 0.83 | triple-collocation sigma / true sigma within 0.7–1.4 in ≥ 75% of confidence bins |
| da3-small | audit_metrics | G4 E_c fixed-point residual | FAIL | AUROC(>15°) 0.971 with vs 0.944 without the E_c signals (Δ +0.027) | adding the E_c residual raises the audit AUROC by ≥ 0.03 |
