# ZoomNest · post-hoc diagnostic (descriptive, no gate)

Defined 2026-12-02 after the HiRoom runs of gate Z1 (docs/ZOOMNEST.md §14). Error = log-depth gradient error (the gates' fine-structure metric). Ratio < 1: the level-2 depth has less error than level 1 on the SAME pixels. Scene-bootstrap 95% CIs, stratified by dataset.

- **frames**: the (region, frame) pairs whose frame level 2 replaced, at GT resolution (what Z1 scores);
- **exact cameras**: the same, every level-2 view read through its exact virtual camera (block nesting otherwise uses DA3's own level-2 camera);
- **own grid**: each level-2 view on its own pixels before any transfer, vs level 1 read along the same rays;
- **classes**: the frames' gradient pairs by what the arm did to the two pixels (level1 = untouched, level2 = both from one level-2 view, seam = from two views, border = blend band / level-1 next to level-2); contribution = share x (arm - level 1), summing to the total difference.

## da3-small · zoomnest_gtcam

| subset | frames: arm / level 1 | exact cameras / level 1 | pairs where arm better | AbsRel arm vs level 1 | own grid: level 2 / level 1 | own grid, inner | views where level 2 better | block views: f_DA3 / f_true, median [IQR] |
|---|---|---|---|---|---|---|---|---|
| all | 1.250 [1.139, 1.391] | 1.667 [1.120, 2.944] | 44 / 708 | 0.0950 vs 0.0419 | 1.005 [0.958, 1.063] | 0.990 [0.944, 1.045] | 391 / 1258 | 0.822 [0.740, 0.989] |
| eth3d | 1.651 [1.372, 1.914] | 1.340 [1.177, 1.543] | 5 / 205 | 0.1169 vs 0.0281 | 1.119 [0.970, 1.349] | 1.073 [0.930, 1.296] | 114 / 439 | 0.995 [0.658, 1.059] |
| hiroom | 1.202 [1.093, 1.342] | 1.706 [1.098, 3.118] | 39 / 503 | 0.0861 vs 0.0476 | 0.991 [0.942, 1.050] | 0.979 [0.933, 1.036] | 277 / 819 | 0.778 [0.750, 0.855] |

| subset | gradient pairs | share | error arm | error level 1 | contribution |
|---|---|---|---|---|---|
| all | level1 | 34.9% | 0.00148 | 0.00148 | +0.000000 |
| all | border | 6.3% | 0.00489 | 0.00150 | +0.000214 |
| all | level2 | 58.8% | 0.00142 | 0.00125 | +0.000097 |
| all | seam | 0.1% | 0.07722 | 0.00219 | +0.000046 |
| all | footprint pixels: level 2 56%, blend 6%, level 1 38% | | | | |
| eth3d | level1 | 34.8% | 0.00048 | 0.00048 | +0.000000 |
| eth3d | border | 3.5% | 0.00454 | 0.00048 | +0.000143 |
| eth3d | level2 | 61.6% | 0.00055 | 0.00036 | +0.000117 |
| eth3d | seam | 0.0% | 0.07718 | 0.00030 | +0.000022 |
| eth3d | footprint pixels: level 2 54%, blend 4%, level 1 42% | | | | |
| hiroom | level1 | 34.9% | 0.00204 | 0.00204 | +0.000000 |
| hiroom | border | 7.9% | 0.00497 | 0.00175 | +0.000254 |
| hiroom | level2 | 57.2% | 0.00194 | 0.00179 | +0.000086 |
| hiroom | seam | 0.1% | 0.07723 | 0.00256 | +0.000059 |
| hiroom | footprint pixels: level 2 56%, blend 7%, level 1 36% | | | | |

| subset | nesting of the view's ROI | own grid: level 2 / level 1 | scenes |
|---|---|---|---|
| all | block | 1.051 [1.011, 1.102] | 29 |
| all | view | 0.982 [0.931, 1.056] | 35 |
| eth3d | block | 1.106 [0.962, 1.348] | 9 |
| eth3d | view | 1.355 [1.164, 1.628] | 8 |
| hiroom | block | 1.041 [1.006, 1.085] | 20 |
| hiroom | view | 0.960 [0.910, 1.029] | 27 |
