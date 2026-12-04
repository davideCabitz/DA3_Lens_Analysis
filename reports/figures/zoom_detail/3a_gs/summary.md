# Demo 3a: Gaussian Splatting started from DA3, with / without the zoomed photos

Held-out photos (never trained on), each test camera refined photometrically with frozen Gaussians (the same for every arm). Primary: the held-out **2x** photos (detail). PSNR / SSIM higher = better, LPIPS lower = better. Setting: released DA3 weights run by us [official]; not an enhancement of DA3 (docs/ZOOM_DETAIL.md).

| arm | start | photos (zoomed) | steps | Gaussians | train min | 2x: PSNR | 2x: SSIM | 2x: LPIPS | 0.5x: PSNR | 0.5x: LPIPS |
|---|---|---|---|---|---|---|---|---|---|---|
| gs_da3 | da3 | 42 (4) | 15000 | 1052511 | 31 | 15.09 | 0.4608 | 0.5139 | 13.03 | 0.6051 |
| gs_da3_nozoom | da3 | 38 (0) | 15000 | 1153841 | 31 | 14.65 | 0.4749 | 0.5667 | 12.82 | 0.6646 |
| gs_colmap | colmap | 42 (4) | 15000 | 1578650 | 31 | 17.54 | 0.5346 | 0.3877 | 14.13 | 0.5642 |
| da3_points | da3 | 42 (4) | 0 | 3000000 | 0 | 9.73 | 0.3703 | 0.9540 | 11.97 | 0.8980 |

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

Differences on the held-out 2x photos (mean of the views; descriptive, 2 views: no statistics):

- the zoomed photos (DA3 start): gs_da3 - gs_da3_nozoom: PSNR +0.44 dB, SSIM -0.0141, LPIPS -0.0528
- DA3 vs COLMAP start: gs_da3 - gs_colmap: PSNR -2.45 dB, SSIM -0.0739, LPIPS +0.1262
- training vs DA3's points as they are: gs_da3 - da3_points: PSNR +5.36 dB, SSIM +0.0905, LPIPS -0.4400
