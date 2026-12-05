# Demo 3b: multi-view stereo with / without the zoomed photos, vs DA3's point cloud

GT-free warp test on the held-out 2x photos (docs/ZOOM_DETAIL.md §4): each arm's 3D points, in the frame of COLMAP on all photos, are rendered into the held-out photo; other photos are warped into it through that geometry. Error = 1 - SSIM (grey, 7 x 7) between the held-out photo and the warped one: lower = the geometry lines up better. `common` = only the pixels every arm covers (the fair comparison). Detail region = the sparse points the held-out photos see. Not an enhancement of DA3.

Renderer: each point is a square at least as wide as the cloud's splat size (median distance to the 4th nearest point in the detail region), so every cloud renders solid where it has points (fix of 2026-12-04, after the second run: squares were rounded down and MVS rendered as a speckle; docs/ZOOM_DETAIL.md §8). Checks stated before the rerun: every arm's render of each 2x view has fill >= 0.8 (covered / covered after closing 7 x 7 holes; a speckle gives ~0.3), and a pair is measurable with >= 1000 pixels whose 7 x 7 window every arm covers.

| arm | points | in the detail region | spacing (per mille of region) | splat size (per mille) | coverage of the 2x views | fill of the 2x views (min) | fill of the sources (min) | warp error, own pixels (median) | warp error, common pixels (median) | Sim(3) residual |
|---|---|---|---|---|---|---|---|---|---|---|
| mvs | 719207 | 468547 | 0.20 | 0.37 | 0.510 | 0.924 | 0.913 | 0.5673 | 0.5210 | 0.0006 |
| mvs_nozoom | 680683 | 433784 | 0.21 | 0.38 | 0.509 | 0.922 | 0.912 | 0.5663 | 0.5207 | 0.0007 |
| da3 | 3000000 | 1823529 | 0.27 | 0.43 | 0.557 | 0.971 | 0.987 | 0.6512 | 0.6197 | 0.0077 |
| da3_nozoom | 3000000 | 1679249 | 0.28 | 0.45 | 0.541 | 0.978 | 0.991 | 0.6452 | 0.6132 | 0.0064 |

**Checks:** renders solid (fill >= 0.8 for every arm and 2x view): **yes**; measurable pairs: **8 / 8** (>= 1000 common window pixels).

Per pair (1 - SSIM on the common pixels; lower = better):

| held-out | source | common window pixels | mvs | mvs_nozoom | da3 | da3_nozoom |
|---|---|---|---|---|---|---|
| IMG_4877 | IMG_4868 (1.0x) | 361823 | 0.4555 | 0.4514 | 0.5377 | 0.5544 |
| IMG_4877 | IMG_4869 (1.0x) | 331112 | 0.4675 | 0.4647 | 0.5362 | 0.5792 |
| IMG_4877 | IMG_4867 (1.0x) | 375212 | 0.5572 | 0.5514 | 0.6347 | 0.6109 |
| IMG_4877 | IMG_4866 (1.0x) | 344724 | 0.5505 | 0.5486 | 0.6650 | 0.6580 |
| IMG_4883 | IMG_4851 (1.0x) | 210934 | 0.4907 | 0.4897 | 0.5625 | 0.5645 |
| IMG_4883 | IMG_4852 (1.0x) | 214709 | 0.5573 | 0.5564 | 0.6115 | 0.6154 |
| IMG_4883 | IMG_4850 (1.0x) | 209561 | 0.4915 | 0.4929 | 0.6279 | 0.6376 |
| IMG_4883 | IMG_4849 (1.0x) | 207671 | 0.5530 | 0.5551 | 0.6690 | 0.6775 |

Pairwise, measurable pairs only (pairs where the first arm has the lower error; median difference):

- mvs vs mvs_nozoom: better in 2 / 8 pairs, median difference +0.0015
- mvs vs da3: better in 8 / 8 pairs, median difference -0.0799
- da3 vs da3_nozoom: better in 6 / 8 pairs, median difference -0.0062
- mvs_nozoom vs da3: better in 8 / 8 pairs, median difference -0.0848

Decisions (§5 rule, stated before the runs: lower common-pixel error in >= 6 of the 8 pairs; a pair that is not measurable counts for neither side):

- **mvs vs mvs_nozoom: no gain** (better in 2 of 8 measurable pairs, 8 in all)
- **da3 vs da3_nozoom: gain** (better in 6 of 8 measurable pairs, 8 in all)

Sources per held-out photo (most shared sparse points): IMG_4877: IMG_4868, IMG_4869, IMG_4867, IMG_4866; IMG_4883: IMG_4851, IMG_4852, IMG_4850, IMG_4849
