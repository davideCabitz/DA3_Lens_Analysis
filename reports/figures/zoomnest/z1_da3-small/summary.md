# Enhancement #5 · ZoomNest · pre-registered gates

Config `zoomnest_analysis.yaml` SHA-256 `e6506c9aacd6` (frozen: e6506c9aacd6). Setting [official]. Scene-bootstrap CIs stratified by dataset; three-way decisions (docs/ZOOMNEST.md §7).

## da3-small

| Gate | Test vs reference | Metric | Estimate [CI] | Rule | Decision |
|---|---|---|---|---|---|
| Z1 | zoomnest_gtcam vs released | roi_fine (eth3d, hiroom) | 1.181 [1.107, 1.272] (95%, n=41) | ratio_at_most 0.9 | **FAIL** |
| Z2a | zoomnest vs released | | | | n.a. (arm not run) |
| Z2b | zoomnest vs released | | | | n.a. (arm not run) |
| Z2c | zoomnest vs released | | | | n.a. (arm not run) |
| Z2d_f1 | zoomnest vs released | | | | n.a. (arm not run) |
| Z2d_cd | zoomnest vs released | | | | n.a. (arm not run) |
| Z3 |  vs  | | | | not tested (fixed sequence: Z2 did not pass) |
| Z4 |  vs  | | | | not tested (fixed sequence) |

Z0 (construction): **n.a.** · Z1 (headroom; FAIL = stop): **FAIL** · Z2 ("ZoomNest adds detail (Small): a PASS, b not FAIL, c and d PASS"): **n.a.**

| Arm | fine-structure error (ETH3D + HiRoom) | ETH3D | HiRoom | ROI AbsRel | DTU local CD (mm) | AUC@30 | F1 | DTU CD | tokens | s / scene | level-2 views | fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| released | 0.00160 | 0.00061 | 0.00196 | 0.0443 | nan | 69.0 | 13.1 | 0.398 | 24340 | 1.8 | 0.0 | 0.0 |
| zoomnest_gtcam | 0.00189 | 0.00091 | 0.00224 | 0.0826 | nan | 100.0 | nan | nan | 65559 | 4.4 | 31.8 | 1.5 |
