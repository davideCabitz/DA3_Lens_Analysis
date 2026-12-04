# Demo 3a: Gaussian Splatting started from DA3, with / without the zoomed photos

Held-out photos (never trained on), each test camera refined photometrically with frozen Gaussians (the same for every arm). Primary: the held-out **2x** photos (detail). PSNR / SSIM higher = better, LPIPS lower = better. Setting: released DA3 weights run by us [official]; not an enhancement of DA3 (docs/ZOOM_DETAIL.md).

| arm | start | photos (zoomed) | camera lr (start -> end) | steps | Gaussians | train min | 2x: PSNR | 2x: SSIM | 2x: LPIPS | 0.5x: PSNR | 0.5x: LPIPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gs_da3 | da3 | 42 (4) | 2e-05 -> 2e-06 | 15000 | 1052511 | 31 | 15.09 | 0.4608 | 0.5139 | 13.03 | 0.6051 |
| gs_da3_nozoom | da3 | 38 (0) | 2e-05 -> 2e-06 | 15000 | 1153841 | 31 | 14.65 | 0.4749 | 0.5667 | 12.82 | 0.6646 |
| gs_colmap | colmap | 42 (4) | 2e-05 -> 2e-06 | 15000 | 1578650 | 31 | 17.54 | 0.5346 | 0.3877 | 14.13 | 0.5642 |
| da3_points | da3 | 42 (4) | - | 0 | 3000000 | 0 | 9.73 | 0.3703 | 0.9540 | 11.97 | 0.8980 |
| gs_da3_po (exploratory) | da3 | 42 (4) | 1e-03 -> 1e-05, per photo | 15000 | 1088562 | 32 | 14.60 | 0.4521 | 0.5496 | 13.01 | 0.6245 |
| gs_da3_nozoom_po (exploratory) | da3 | 38 (0) | 1e-03 -> 1e-05, per photo | 15000 | 1253606 | 32 | 14.67 | 0.4753 | 0.5402 | 13.17 | 0.6348 |
| gs_colmap_nozoom (exploratory) | colmap | 38 (0) | 2e-05 -> 2e-06 | 15000 | 1536447 | 32 | 17.54 | 0.5271 | 0.3777 | 14.27 | 0.5071 |
| gs_colmap_1x (exploratory) | colmap | 34 (0) | 2e-05 -> 2e-06 | 15000 | 1677921 | 32 | 17.35 | 0.5248 | 0.3688 | 12.82 | 0.5433 |
| gs_colmap_1x2x (exploratory) | colmap | 38 (4) | 2e-05 -> 2e-06 | 15000 | 1661442 | 33 | 17.76 | 0.5331 | 0.3822 | 13.38 | 0.5401 |
| gs_colmap_1xv2x (exploratory) | colmap | 38 (4) | 2e-05 -> 2e-06 | 15000 | 1633898 | 32 | 17.81 | 0.5347 | 0.3906 | 12.72 | 0.5506 |

Per view:

| arm | view | lens | PSNR | SSIM | LPIPS | coverage | test-camera refinement (deg / x scene) |
|---|---|---|---|---|---|---|---|
| gs_da3 | IMG_4877 | 2.0x | 14.11 | 0.3898 | 0.5521 | 0.999 | 1.74 / 0.0202 |
| gs_da3 | IMG_4878 | 0.6x | 12.94 | 0.3251 | 0.6825 | 0.795 | 3.21 / 0.0348 |
| gs_da3 | IMG_4883 | 2.0x | 16.07 | 0.5317 | 0.4757 | 0.989 | 0.49 / 0.0015 |
| gs_da3 | IMG_4884 | 0.6x | 13.12 | 0.3937 | 0.5277 | 0.990 | 0.63 / 0.0084 |
| gs_da3_nozoom | IMG_4877 | 2.0x | 13.98 | 0.4274 | 0.6737 | 1.000 | 0.60 / 0.0045 |
| gs_da3_nozoom | IMG_4878 | 0.6x | 12.43 | 0.4420 | 0.8203 | 1.000 | 17.03 / 0.0597 |
| gs_da3_nozoom | IMG_4883 | 2.0x | 15.33 | 0.5224 | 0.4597 | 0.995 | 0.49 / 0.0032 |
| gs_da3_nozoom | IMG_4884 | 0.6x | 13.22 | 0.4060 | 0.5089 | 0.985 | 2.72 / 0.0183 |
| gs_colmap | IMG_4877 | 2.0x | 17.25 | 0.5028 | 0.4302 | 1.000 | 0.14 / 0.0035 |
| gs_colmap | IMG_4878 | 0.6x | 14.69 | 0.4054 | 0.6233 | 0.963 | 0.18 / 0.0046 |
| gs_colmap | IMG_4883 | 2.0x | 17.83 | 0.5665 | 0.3453 | 1.000 | 0.08 / 0.0019 |
| gs_colmap | IMG_4884 | 0.6x | 13.58 | 0.4022 | 0.5052 | 0.994 | 0.74 / 0.0624 |
| da3_points | IMG_4877 | 2.0x | 11.16 | 0.3922 | 0.9384 | 0.970 | 19.57 / 0.2135 |
| da3_points | IMG_4878 | 0.6x | 12.42 | 0.4542 | 0.9164 | 0.977 | 16.63 / 0.3922 |
| da3_points | IMG_4883 | 2.0x | 8.29 | 0.3484 | 0.9695 | 0.856 | 7.09 / 0.2071 |
| da3_points | IMG_4884 | 0.6x | 11.52 | 0.4041 | 0.8796 | 0.635 | 12.93 / 0.4070 |
| gs_da3_po | IMG_4877 | 2.0x | 13.73 | 0.3867 | 0.6257 | 1.000 | 2.01 / 0.0335 |
| gs_da3_po | IMG_4878 | 0.6x | 12.85 | 0.3440 | 0.7244 | 0.799 | 7.56 / 0.0533 |
| gs_da3_po | IMG_4883 | 2.0x | 15.48 | 0.5176 | 0.4736 | 0.996 | 1.10 / 0.0092 |
| gs_da3_po | IMG_4884 | 0.6x | 13.17 | 0.4187 | 0.5246 | 0.991 | 1.26 / 0.0148 |
| gs_da3_nozoom_po | IMG_4877 | 2.0x | 13.63 | 0.4332 | 0.6440 | 1.000 | 0.77 / 0.0110 |
| gs_da3_nozoom_po | IMG_4878 | 0.6x | 13.02 | 0.4261 | 0.7612 | 0.892 | 9.45 / 0.0350 |
| gs_da3_nozoom_po | IMG_4883 | 2.0x | 15.70 | 0.5174 | 0.4365 | 0.996 | 0.17 / 0.0025 |
| gs_da3_nozoom_po | IMG_4884 | 0.6x | 13.33 | 0.4131 | 0.5085 | 0.981 | 1.25 / 0.0155 |
| gs_colmap_nozoom | IMG_4877 | 2.0x | 17.45 | 0.4950 | 0.4179 | 0.999 | 0.22 / 0.0034 |
| gs_colmap_nozoom | IMG_4878 | 0.6x | 14.54 | 0.3847 | 0.5965 | 0.901 | 1.13 / 0.0154 |
| gs_colmap_nozoom | IMG_4883 | 2.0x | 17.64 | 0.5592 | 0.3374 | 1.000 | 0.08 / 0.0030 |
| gs_colmap_nozoom | IMG_4884 | 0.6x | 13.99 | 0.4403 | 0.4178 | 0.998 | 0.95 / 0.0060 |
| gs_colmap_1x | IMG_4877 | 2.0x | 17.24 | 0.4962 | 0.4119 | 0.999 | 0.16 / 0.0016 |
| gs_colmap_1x | IMG_4878 | 0.6x | 12.53 | 0.3514 | 0.6473 | 0.856 | 1.35 / 0.1507 |
| gs_colmap_1x | IMG_4883 | 2.0x | 17.46 | 0.5534 | 0.3257 | 1.000 | 0.16 / 0.0017 |
| gs_colmap_1x | IMG_4884 | 0.6x | 13.11 | 0.4202 | 0.4394 | 0.951 | 0.82 / 0.0054 |
| gs_colmap_1x2x | IMG_4877 | 2.0x | 17.96 | 0.5065 | 0.4164 | 0.999 | 0.16 / 0.0018 |
| gs_colmap_1x2x | IMG_4878 | 0.6x | 13.59 | 0.3479 | 0.6262 | 0.758 | 0.23 / 0.0056 |
| gs_colmap_1x2x | IMG_4883 | 2.0x | 17.57 | 0.5596 | 0.3479 | 1.000 | 0.20 / 0.0020 |
| gs_colmap_1x2x | IMG_4884 | 0.6x | 13.17 | 0.4164 | 0.4540 | 0.959 | 0.93 / 0.0058 |
| gs_colmap_1xv2x | IMG_4877 | 2.0x | 17.96 | 0.5066 | 0.4294 | 0.999 | 0.14 / 0.0021 |
| gs_colmap_1xv2x | IMG_4878 | 0.6x | 12.54 | 0.3588 | 0.6476 | 0.880 | 1.04 / 0.0399 |
| gs_colmap_1xv2x | IMG_4883 | 2.0x | 17.66 | 0.5628 | 0.3517 | 1.000 | 0.24 / 0.0019 |
| gs_colmap_1xv2x | IMG_4884 | 0.6x | 12.90 | 0.4275 | 0.4535 | 0.960 | 1.00 / 0.0043 |

Differences on the held-out 2x photos (mean of the views; descriptive, 2 views: no statistics):

- the zoomed photos (DA3 start): gs_da3 - gs_da3_nozoom: PSNR +0.44 dB, SSIM -0.0141, LPIPS -0.0528
- DA3 vs COLMAP start: gs_da3 - gs_colmap: PSNR -2.45 dB, SSIM -0.0739, LPIPS +0.1262
- training vs DA3's points as they are: gs_da3 - da3_points: PSNR +5.36 dB, SSIM +0.0905, LPIPS -0.4400
- the zoomed photos (COLMAP start) [exploratory]: gs_colmap - gs_colmap_nozoom: PSNR -0.00 dB, SSIM +0.0075, LPIPS +0.0101
- strong vs standard camera correction (DA3 start) [exploratory]: gs_da3_po - gs_da3: PSNR -0.49 dB, SSIM -0.0086, LPIPS +0.0357
- DA3 start with strong camera correction vs COLMAP start [exploratory]: gs_da3_po - gs_colmap: PSNR -2.94 dB, SSIM -0.0825, LPIPS +0.1619
- the zoomed photos (DA3 start, strong camera correction) [exploratory]: gs_da3_po - gs_da3_nozoom_po: PSNR -0.06 dB, SSIM -0.0231, LPIPS +0.0094
- the zoomed photos without any 0.5x photo (COLMAP start) [exploratory]: gs_colmap_1x2x - gs_colmap_1x: PSNR +0.41 dB, SSIM +0.0083, LPIPS +0.0134
- real vs virtual 2x photos (same framing and count) [exploratory]: gs_colmap_1x2x - gs_colmap_1xv2x: PSNR -0.05 dB, SSIM -0.0016, LPIPS -0.0084
- virtual 2x photos (framing and views, no new detail) [exploratory]: gs_colmap_1xv2x - gs_colmap_1x: PSNR +0.46 dB, SSIM +0.0099, LPIPS +0.0218

Decisions (rules stated before the runs; 2 test views, descriptive):

- **§5, registered: zoomed photos, DA3 start** (gs_da3 vs gs_da3_nozoom): **no clear gain** (IMG_4877: PSNR +0.13, SSIM -0.0376, LPIPS -0.1216; IMG_4883: PSNR +0.74, SSIM +0.0093, LPIPS +0.0160)
- **§5b E1, exploratory: zoomed photos, COLMAP start** (gs_colmap vs gs_colmap_nozoom): **no clear gain** (IMG_4877: PSNR -0.20, SSIM +0.0077, LPIPS +0.0123; IMG_4883: PSNR +0.19, SSIM +0.0073, LPIPS +0.0079)
- **§5b E3, exploratory: zoomed photos, DA3 start with strong camera correction** (gs_da3_po vs gs_da3_nozoom_po): **no clear gain** (IMG_4877: PSNR +0.10, SSIM -0.0465, LPIPS -0.0183; IMG_4883: PSNR -0.22, SSIM +0.0002, LPIPS +0.0371)
- **§5c E4, exploratory: zoomed photos without the 0.5x photos, COLMAP start** (gs_colmap_1x2x vs gs_colmap_1x): **no clear gain** (IMG_4877: PSNR +0.72, SSIM +0.0103, LPIPS +0.0045; IMG_4883: PSNR +0.11, SSIM +0.0062, LPIPS +0.0223)
- **§5c E5, exploratory: real vs virtual 2x photos (optical detail)** (gs_colmap_1x2x vs gs_colmap_1xv2x): **no clear gain** (IMG_4877: PSNR -0.00, SSIM -0.0001, LPIPS -0.0130; IMG_4883: PSNR -0.09, SSIM -0.0032, LPIPS -0.0038)
- **§5b E2, exploratory: DA3 start with strong camera correction vs COLMAP start** (mean 2x PSNR within 0.5 dB): **COLMAP start better** (-2.94 dB)

Training cameras vs COLMAP on all photos (EXIF intrinsics fixed), after a Sim(3) on the camera centres: at the start and after training. Rotation in degrees and in pixels at each photo's EXIF focal length; centre error relative to the median camera distance from the centroid; focal = the start's focal length / EXIF (DA3's camera head; the training itself uses EXIF). 3DGS needs about 1 px of consistency.

| arm | cameras | rotation deg: median / max | rotation px: median / max | centre error: median / max | start focal / EXIF: min-max | worst photos |
|---|---|---|---|---|---|---|
| gs_da3 | start | 0.79 / 7.74 | 16 / 264 | 0.012 / 0.131 | 0.921-1.075 | IMG_4886 (0.6x) 7.7 deg, IMG_4885 (2.0x) 6.8 deg, IMG_4843 (1.0x) 4.9 deg |
| gs_da3 | trained | 0.81 / 7.56 | 16 / 262 | 0.012 / 0.134 |  | IMG_4886 (0.6x) 7.6 deg, IMG_4885 (2.0x) 6.8 deg, IMG_4843 (1.0x) 4.9 deg |
| gs_da3_nozoom | start | 0.74 / 2.72 | 13 / 45 | 0.009 / 0.065 | 0.921-1.091 | IMG_4886 (0.6x) 2.7 deg, IMG_4870 (1.0x) 2.3 deg, IMG_4873 (1.0x) 2.3 deg |
| gs_da3_nozoom | trained | 0.61 / 2.49 | 11 / 45 | 0.006 / 0.059 |  | IMG_4886 (0.6x) 2.5 deg, IMG_4870 (1.0x) 2.3 deg, IMG_4873 (1.0x) 2.3 deg |
| gs_colmap | start | 0.11 / 0.16 | 2 / 6 | 0.001 / 0.002 |  | IMG_4879 (2.0x) 0.2 deg, IMG_4842 (1.0x) 0.1 deg, IMG_4866 (1.0x) 0.1 deg |
| gs_colmap | trained | 0.13 / 0.30 | 2 / 8 | 0.002 / 0.005 |  | IMG_4882 (0.6x) 0.3 deg, IMG_4876 (0.6x) 0.3 deg, IMG_4880 (0.6x) 0.2 deg |
| da3_points | start | 0.79 / 7.74 | 16 / 264 | 0.012 / 0.131 | 0.921-1.075 | IMG_4886 (0.6x) 7.7 deg, IMG_4885 (2.0x) 6.8 deg, IMG_4843 (1.0x) 4.9 deg |
| da3_points | trained | 0.79 / 7.74 | 16 / 264 | 0.012 / 0.131 |  | IMG_4886 (0.6x) 7.7 deg, IMG_4885 (2.0x) 6.8 deg, IMG_4843 (1.0x) 4.9 deg |
| gs_da3_po | start | 0.79 / 7.74 | 16 / 264 | 0.012 / 0.131 | 0.921-1.075 | IMG_4886 (0.6x) 7.7 deg, IMG_4885 (2.0x) 6.8 deg, IMG_4843 (1.0x) 4.9 deg |
| gs_da3_po | trained | 0.80 / 6.25 | 16 / 242 | 0.013 / 0.108 |  | IMG_4885 (2.0x) 6.3 deg, IMG_4886 (0.6x) 6.2 deg, IMG_4843 (1.0x) 4.8 deg |
| gs_da3_nozoom_po | start | 0.74 / 2.72 | 13 / 45 | 0.009 / 0.065 | 0.921-1.091 | IMG_4886 (0.6x) 2.7 deg, IMG_4870 (1.0x) 2.3 deg, IMG_4873 (1.0x) 2.3 deg |
| gs_da3_nozoom_po | trained | 0.42 / 2.31 | 8 / 45 | 0.006 / 0.057 |  | IMG_4872 (1.0x) 2.3 deg, IMG_4873 (1.0x) 2.2 deg, IMG_4886 (0.6x) 2.1 deg |
| gs_colmap_nozoom | start | 0.11 / 0.28 | 2 / 5 | 0.001 / 0.004 |  | IMG_4874 (1.0x) 0.3 deg, IMG_4876 (0.6x) 0.3 deg, IMG_4873 (1.0x) 0.2 deg |
| gs_colmap_nozoom | trained | 0.13 / 0.36 | 2 / 5 | 0.002 / 0.005 |  | IMG_4876 (0.6x) 0.4 deg, IMG_4882 (0.6x) 0.3 deg, IMG_4874 (1.0x) 0.3 deg |
| gs_colmap_1x | start | 0.17 / 0.34 | 3 / 7 | 0.002 / 0.007 |  | IMG_4842 (1.0x) 0.3 deg, IMG_4841 (1.0x) 0.3 deg, IMG_4843 (1.0x) 0.3 deg |
| gs_colmap_1x | trained | 0.21 / 0.33 | 4 / 6 | 0.003 / 0.008 |  | IMG_4867 (1.0x) 0.3 deg, IMG_4841 (1.0x) 0.3 deg, IMG_4842 (1.0x) 0.3 deg |
| gs_colmap_1x2x | start | 0.20 / 0.32 | 4 / 10 | 0.002 / 0.005 |  | IMG_4866 (1.0x) 0.3 deg, IMG_4867 (1.0x) 0.3 deg, IMG_4842 (1.0x) 0.3 deg |
| gs_colmap_1x2x | trained | 0.20 / 0.35 | 4 / 12 | 0.002 / 0.006 |  | IMG_4841 (1.0x) 0.4 deg, IMG_4842 (1.0x) 0.4 deg, IMG_4843 (1.0x) 0.3 deg |
| gs_colmap_1xv2x | start | 0.16 / 0.38 | 3 / 7 | 0.002 / 0.009 |  | IMG_4841 (1.0x) 0.4 deg, IMG_4842 (1.0x) 0.4 deg, IMG_4843 (1.0x) 0.4 deg |
| gs_colmap_1xv2x | trained | 0.14 / 0.44 | 3 / 8 | 0.002 / 0.009 |  | IMG_4841 (1.0x) 0.4 deg, IMG_4842 (1.0x) 0.4 deg, IMG_4843 (1.0x) 0.4 deg |

Training-view fit (PSNR on the training photos, last logged step): gs_da3 23.44, gs_da3_nozoom 23.32, gs_colmap 25.44, gs_da3_po 23.90, gs_da3_nozoom_po 23.45, gs_colmap_nozoom 25.47, gs_colmap_1x 26.34, gs_colmap_1x2x 26.13, gs_colmap_1xv2x 25.81
