# Demo 3b: multi-view stereo with / without the zoomed photos, vs DA3's point cloud

GT-free warp test on the held-out 2x photos (docs/ZOOM_DETAIL.md §4): each arm's 3D points, in the frame of COLMAP on all photos, are rendered into the held-out photo; other photos are warped into it through that geometry. Error = 1 - SSIM (grey, 7 x 7) between the held-out photo and the warped one: lower = the geometry lines up better. `common` = only the pixels every arm covers (the fair comparison). Detail region = the sparse points the held-out photos see. Not an enhancement of DA3.

| arm | points | in the detail region | spacing (per mille of region) | coverage of the 2x views | warp error, own pixels (median) | warp error, common pixels (median) | Sim(3) residual |
|---|---|---|---|---|---|---|---|
| mvs | 719207 | 468547 | 0.20 | 0.239 | 0.6693 | 0.6501 | 0.0006 |
| mvs_nozoom | 680683 | 433784 | 0.21 | 0.249 | 0.6756 | 0.6356 | 0.0007 |
| da3 | 3000000 | 1823529 | 0.27 | 0.521 | 0.6447 | 0.7375 | 0.0077 |
| da3_nozoom | 3000000 | 1679249 | 0.28 | 0.504 | 0.6363 | 0.7824 | 0.0064 |

Pairwise, common pixels (pairs where the first arm has the lower error; median difference):

- mvs vs mvs_nozoom: better in 1 / 4 pairs, median difference +0.0060
- mvs vs da3: better in 4 / 4 pairs, median difference -0.0873
- da3 vs da3_nozoom: better in 4 / 4 pairs, median difference -0.0350
- mvs_nozoom vs da3: better in 4 / 4 pairs, median difference -0.1019

Sources per held-out photo (most shared sparse points): IMG_4877: IMG_4868, IMG_4869, IMG_4867, IMG_4866; IMG_4883: IMG_4851, IMG_4852, IMG_4850, IMG_4849
