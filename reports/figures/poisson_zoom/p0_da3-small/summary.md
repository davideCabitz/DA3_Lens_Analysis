# Enhancement #6 · poisson_zoom · gate P0

Config `poisson_zoom_analysis.yaml` SHA-256 `71caf8474836`. Setting [official]. Scene-bootstrap 95% CIs stratified by dataset; three-way decisions (docs/POISSON_ZOOM.md §6). Fine-structure error = #5's log-depth gradient error at GT resolution (lower is better); pairs = (region, frame) pairs whose frame has its own level-2 views.

## da3-small

| Gate | Test vs reference | Estimate [CI] | Rule | Decision |
|---|---|---|---|---|
| P0a | poisson (λ=0.01) / level 1, fine structure | 0.9679 [0.9413, 0.995] (n=41) | ratio_at_most 0.95 | **INCONCLUSIVE** |
| P0b | poisson real / virtual-zoom control | 1.003 [0.9975, 1.009] (n=41) | ratio below 1.0 | **INCONCLUSIVE** |
| P0c | order real < virtual < level 1 | real/virtual 1.003, virtual/level 1 0.9647 | point estimates | **does not hold** |
| P0d | poisson − level 1, ROI AbsRel | 0.0003633 [-8.608e-05, 0.000865] (n=41) | at_most 0.005 | **PASS** |

**P0 (PASS iff a PASS, b PASS, c holds, d PASS): not passed** -> #6 stops here (pre-registered, docs/POISSON_ZOOM.md §6).

| Arm | Variant | replaced pairs: ratio to level 1 [CI] | ETH3D | HiRoom | all pairs (Z1-comparable) |
|---|---|---|---|---|---|
| pz_gtcam_virtual | level1 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| pz_gtcam_virtual | poisson_l0 | 0.977 [0.939, 1.015] | 1.028 [0.993, 1.092] | 0.970 [0.930, 1.012] | 0.989 [0.964, 1.014] |
| pz_gtcam_virtual | poisson_l0.01 | 0.965 [0.936, 0.992] | 1.010 [1.001, 1.027] | 0.959 [0.929, 0.989] | 0.979 [0.960, 0.996] |
| pz_gtcam_virtual | poisson_l0.1 | 0.976 [0.962, 0.991] | 1.003 [0.998, 1.014] | 0.973 [0.958, 0.989] | 0.985 [0.976, 0.994] |
| pz_gtcam_virtual | poisson_nested | 1.003 [0.963, 1.041] | 1.069 [1.034, 1.116] | 0.996 [0.954, 1.036] | 1.005 [0.979, 1.028] |
| pz_gtcam_virtual | replace | 1.223 [1.105, 1.375] | 1.505 [1.231, 2.005] | 1.189 [1.069, 1.351] | 1.166 [1.087, 1.261] |
| pz_gtcam | level1 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| pz_gtcam | poisson_l0 | 0.979 [0.944, 1.018] | 1.022 [0.982, 1.092] | 0.974 [0.937, 1.015] | 0.990 [0.966, 1.015] |
| pz_gtcam | poisson_l0.01 | 0.968 [0.941, 0.995] | 1.008 [1.001, 1.021] | 0.963 [0.936, 0.994] | 0.981 [0.963, 0.998] |
| pz_gtcam | poisson_l0.1 | 0.978 [0.965, 0.992] | 1.002 [0.998, 1.012] | 0.975 [0.961, 0.991] | 0.986 [0.978, 0.995] |
| pz_gtcam | poisson_nested | 1.007 [0.970, 1.042] | 1.100 [1.044, 1.139] | 0.996 [0.958, 1.030] | 1.007 [0.983, 1.030] |
| pz_gtcam | replace | 1.250 [1.139, 1.391] | 1.651 [1.372, 1.914] | 1.202 [1.093, 1.342] | 1.181 [1.107, 1.272] |

Solver (exact cameras, every λ): 1095 frame solves, fine-grid factor median 2, unknowns median 304228, CG share 0.51, max relative residual 1.0e-10, 102.8 min; edges taking the level-2 difference 99.5%, occlusion 0.32%, seams 0.14%; median |change| / depth 0.0016.
Level 1 real vs virtual run, max |difference| of the per-scene error: 0 (must be 0: one level-1 pass).
Reproduction, level1 vs Z1 released (eth3d mean): 11 scenes, max relative difference 4.58e-08.
Reproduction, level1 vs Z1 released (hiroom mean): 30 scenes, max relative difference 6.76e-11.
Reproduction, replace vs Z1 zoomnest_gtcam (eth3d mean): 11 scenes, max relative difference 0.00e+00.
Reproduction, replace vs Z1 zoomnest_gtcam (hiroom mean): 30 scenes, max relative difference 0.00e+00.
