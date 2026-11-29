# Enhancement 1: DA3 Self-Audit, original DA3 vs DA3 + Self-Audit

**Status (2026-11-26): full run on DA3-Small done; the enhancement failed its gates.**
- Full run: Kaggle T4, commit `7779f8a`, `MAX_SCENES = 0`, all scenes of HiRoom (30), 7Scenes (7) and
  DTU-64 (13); setting **[official]**; 2 h 44 min.
- **Gates (§4.4): G1 n.a., G2 PASS, G3 FAIL, G4 FAIL.**
  - G1 cannot be decided: only 2 of 1,827 views have a gross failure (> 15°).
  - G2 passes only on the oracle's headroom (DTU-64) and on fusion (HiRoom).
- **Core claim not supported.** The audit score is not a better reliability signal than DA3's own depth
  confidence (§4.1, §4.5), and the GT-free depth calibration is miscalibrated (§4.3).
- **What holds (§4.5):**
  - per-view head/ray **fusion** gives a small, significant pose gain on HiRoom (AUC@3 +1.2, AUC@30 +1.1);
  - an **oracle** choice shows ≈ 2 AUC@3 of real headroom that the signals do not capture.
  These are measured findings, kept as such. The paired statistics in §4.5 are **post-hoc**: the gates
  were point thresholds without a statistical plan.
- **The baseline reproduces the paper** on these datasets: camera-head AUC@3 / AUC@30 are within
  0.6 points of DA3-Small in Tab. 2 (§4.2).
- **DA3-Base:** not run. The gates failed by margins unlikely to depend on model size, and the project
  moved on to enhancement #4 (docs/LENS.md).
- The smoke test (§4.0, `MAX_SCENES = 2`) is kept for the record only.

Origin of the idea: rank 1 of the multi-agent study,
[docs/da3_enhancement_report.md](../docs/da3_enhancement_report.md) §4.2 (merges ideas A2, C1, F3
and F2). It passed the novelty check: the signals and the GT-free calibration below were not
found in the literature (§3.4 there).

## 1. Idea in one paragraph

DA3 estimates every camera twice: once with the camera head D_C and once through the ray map. The
ray map has six numbers per pixel, far more than a pinhole camera needs. DA3 can also take its own
cameras back in through the camera encoder E_c. VGGT and π³ have neither a second camera decoder
nor a pose input. The Self-Audit turns this redundancy into three things the original DA3 does not
provide, without retraining anything:
1. a per-view reliability score;
2. a per-view choice between head and ray poses;
3. a depth uncertainty calibrated per scene without ground truth.

## 2. What was implemented

| Part | Code | What it does |
|---|---|---|
| Signals | `src/da3/enhancements/self_audit/signals.py` | Per view, all oriented so larger = less reliable: (a) head-vs-ray gap in rotation, centre and focal, after a Sim(3) alignment of the ray poses; (b) spread of the ray origins (Eq. 1 expects one centre); (c) angular residual of the best pinhole fit to the ray field (Eq. 2); (d) DA3's own depth / ray confidence; (e) cross-view depth reprojection disagreement (occlusion-aware); (f) **E_c fixed-point residual**: how much depth, camera and rays move when DA3 is re-run conditioned on its own cameras (one extra pass, global rotation removed) |
| Audit model | `models.py` | Ridge regression of log(1 + per-view pose error) on the signals. Fitted **leave-one-dataset-out**: it is never fitted on the dataset it is tested on |
| Pose source | `pose_sources.py` | Ray poses Sim(3)-aligned onto the head poses. Per view: **choice** of the source predicted to be more accurate, or **inverse-variance fusion** (quaternion average, centre, intrinsics). Oracle choice (uses GT) as upper bound |
| GT-free calibration | `triple_collocation.py` | σ(c) = a·c^(−b) for the log-depth error, per scene, by triple collocation on points seen by three views; gross outliers (occlusions) trimmed per triplet |
| Dump | `dump.py` + `scripts/eval_bench.py --dump-audit` | During the GPU benchmark run: official RANSAC ray poses (pinned official routine), our DLT ray poses, pooled ray map, E_c re-pass. The exported benchmark results are unchanged; a unit test checks they are bit-identical |
| Analysis | `scripts/self_audit_eval.py` | Builds the per-view table, fits the models, computes A/B/C and the gates, replays the pose variants through the released harness, writes records, figures, CSV and a summary |
| Comparison | `src/da3/compare/`, notebook `09_compare_all` | Standard result records shared by all enhancements; tables with differences to the original DA3 under one protocol |

## 3. Experimental setup

- **Weights:** DA3-Small and DA3-Base, released (Apache-2.0); network unchanged.
- **Data and protocol:**
  - DA3-BENCH HiRoom, 7Scenes and DTU-64 (DTU-64 counts for pose only, as in the paper).
  - Released harness at commit 3d835ec: ≤ 100 frames per scene (seed 42), evo Umeyama + RANSAC,
    TSDF, F1 / Chamfer.
  - Reference view "first", as in the 03_eval baseline.
- **Scope compared with the paper's Sec. 6:** same metrics (AUC@3, AUC@30, F1) and the same
  harness, on 3 of the paper's 5 datasets. Not run:
  - **ETH3D and ScanNet++**: compute budget, see §6;
  - **reconstruction with GT poses** ("w/ pose" column of Tab. 3): the Self-Audit only changes the
    predicted cameras, so with GT cameras the result equals the original DA3 by construction;
  - **full DTU (Chamfer in mm)**: DTU-64 is scored on pose only;
  - **novel view synthesis and monocular depth**: depth and Gaussians are unchanged.
- **Per-view GT error:** for view i, the median over the other views j of max(RRA_ij, RTA_ij).
  This is the paper's pairwise definition behind pose AUC. Failure = rotation error > 15° (gross)
  or > 5°.

The three comparisons, each against what the original DA3 offers:

| | Original DA3 | DA3 + Self-Audit | Metrics |
|---|---|---|---|
| **A. Failure detection** | depth confidence (−mean log c per view) | audit score | AUROC (> 15°, > 5°), Spearman, AURC (risk–coverage, error clipped at 30°) |
| **B. Pose source** | camera head (API default); ray map with the official RANSAC (official option); ray map with our DLT | per-view choice; per-view fusion; oracle choice (upper bound) | Sec. 6 AUC@3 / AUC@30, F1 without poses: depth identical in all rows, only the cameras differ |
| **C. Depth uncertainty** (HiRoom, 7Scenes) | confidence calibrated with GT on the *other* datasets (σ = a·c^(−b)) | per-scene triple collocation, no GT | empirical coverage of 50% / 90% Gaussian intervals and its error, NLL; upper bound = per-scene GT fit; AUSE of the confidence ranking (same for all) |

**Go/no-go gates** (report §4.2):
- **G1:** Spearman(head–ray gap or pinhole residual, rotation error) ≥ 0.3 and AUROC(> 15°) ≥ 0.7
  on ≥ 2 datasets.
- **G2:** oracle − better single source ≥ 2 AUC@3, or fusion ≥ +0.5 AUC@3, on most datasets.
- **G3:** triple-collocation σ / true σ within 0.7–1.4 in ≥ 75% of the confidence bins.
- **G4:** the E_c residual raises the audit AUROC by ≥ 0.03.

## 4. Results [official]

### 4.0 Smoke test (limited run, not reportable)
Kaggle, notebook `05_self_audit`, 2026-11-25, commit `e8676fd`; DA3-Small, 2 scenes each of HiRoom,
7Scenes, DTU-64 (≤ 100 frames); tag `sa_da3-small_hiroom-7scenes-dtu64_limited2`. Records in
`experiments/results/{baseline,self_audit}/`, summary and figures in
[figures/self_audit/limited2/](figures/self_audit/limited2/summary.md).

**What it shows about the pipeline (this is its purpose):**
- the GPU run, the dump, the leave-one-dataset-out audit, the harness replays of the pose variants
  and the TSDF / F1 scoring all ran end to end (F1 present for HiRoom and 7Scenes; DTU-64 counts for
  pose only, as planned);
- the numbers are in the range of the paper for DA3-Small [paper, Tab. 2: HiRoom 9.5 / 75.2,
  DTU 30.6 / 91.2, 7Scenes 14.0 / 78.7 AUC@3 / AUC@30]: ours on 2 scenes are HiRoom 3.9 / 70.3,
  DTU-64 40.7 / 93.1, 7Scenes 29.3 / 88.3. With 2 scenes the gaps are within scene-to-scene variation;
  DTU-64 is a subset of DTU. The full run decides.

**Sec. 6, pose source (only the cameras differ; depth identical):**

| Variant | 7Scenes AUC@3 / @30 / F1 | DTU-64 AUC@3 / @30 | HiRoom AUC@3 / @30 / F1 |
|---|---|---|---|
| camera head (original, API default) | 29.3 / 88.3 / 50.9 | 40.7 / 93.1 | 3.9 / 70.3 / 9.4 |
| ray map, official RANSAC (original option) | 32.4 / 89.2 / 53.8 | 33.2 / 91.9 | 3.6 / 70.5 / 17.4 |
| ray map, our DLT | 22.6 / 87.1 / – | 1.9 / 79.6 | 1.0 / 60.9 / – |
| Self-Audit per-view choice | 29.4 / 88.3 / 50.3 | 35.1 / 92.1 | 2.8 / 67.2 / 11.3 |
| Self-Audit per-view fusion | 31.6 / 88.9 / 53.5 | 38.1 / 92.8 | 3.9 / 69.3 / 8.5 |
| oracle choice (uses GT, upper bound) | 33.9 / 89.5 / – | 43.3 / 93.4 | 3.7 / 72.8 / – |

**Observations to verify in the full run (not conclusions):**
- **Our DLT ray solver is much worse than the official RANSAC solver** (DTU-64 AUC@3 1.9 vs 33.2). The
  report expected a 0.3–0.6° difference; this is far larger, so the DLT poses should not be used for
  any headline number, and the cause (no confidence weighting / no outlier rejection in Eq. 2) is worth
  a note in the baseline report.
- The oracle beats the best single source by +1.5 (7Scenes) and +2.6 (DTU-64) AUC@3: there is some
  headroom in choosing the pose source per view, but the audit's choice does not capture it yet
  (it is fitted on very few views here).
- Failure detection (A): on the pooled views the audit's AUROC(>15°) is 0.986 vs 0.948 for DA3's
  confidence, but only HiRoom has gross failures (1 of the 3 datasets), so G1 is "n.a." in this run.
- Depth uncertainty (C): triple collocation gives 90% coverage 0.93 (HiRoom) / 0.72 (7Scenes) without GT,
  vs 0.997 / 0.82 for the GT-calibrated confidence; G3 = 62% of bins within [0.7, 1.4] (needs ≥ 75%).
- Gates on this run (informative only): G1 n.a., G2 FAIL, G3 FAIL, G4 FAIL (the E_c residual adds
  +0.003 AUROC, criterion +0.03).

### Full run: what was run

**Full run (2026-11-26):** Kaggle T4, commit `7779f8a`, DA3-Small, all scenes, tag
`sa_da3-small_hiroom-7scenes-dtu64`.
- Records: `experiments/results/baseline/` (head, ray_official, ray_dlt) and
  `experiments/results/self_audit/` (audit_fuse, audit_select, oracle_select, self_audit).
- Summary, figures and per-view table: [figures/self_audit/full_da3-small/](figures/self_audit/full_da3-small/summary.md).
- Post-hoc statistics: [posthoc_stats.md](figures/self_audit/full_da3-small/posthoc_stats.md).
- Reproducibility: the camera-head baseline gives **identical pose AUC** to the released DA3-Small run of
  the LoRA session (2026-11-25, commit `7e12db1`). Its F1 differs per scene by ≤ 0.13 (HiRoom) and
  ≤ 0.14 (7Scenes) points (sd 0.05–0.07, mean ≈ 0): TSDF / RANSAC non-determinism. Mean F1 differences
  below ≈ 0.1 point are noise.

### 4.1 A. Failure detection (DA3-Small, leave-one-dataset-out audit)

Per-view failure = rotation error of the camera head above the threshold (as in `summary.md`).
"DA3 conf" = −mean log depth confidence of the view (what the original DA3 offers).

| Dataset | Views (failures > 5° / > 15°) | AUROC > 15° (DA3 conf → audit) | AUROC > 5° | Spearman | AURC (deg, ↓) |
|---|---|---|---|---|---|
| HiRoom | 400 (40 / 2) | 0.883 → 0.868 | 0.898 → 0.846 | 0.474 → 0.314 | 5.29 → 5.84 |
| 7Scenes | 700 (51 / 0) | n.a. → n.a. | 0.794 → 0.836 | 0.466 → 0.293 | 4.30 → 4.84 |
| DTU-64 | 727 (5 / 0) | n.a. → n.a. | 0.663 → 0.836 | 0.256 → 0.325 | 2.60 → 2.56 |
| All | 1,827 (96 / 2) | 0.936 → 0.971 | 0.805 → 0.762 | 0.305 → 0.109 | 3.80 → 4.30 |
| DA3-Base | not run | | | | |

Oracle AURC (views sorted by the true error): HiRoom 4.05, 7Scenes 3.35, DTU-64 2.14, all 2.73.

**Reading:**
- The audit ranks views **worse** than DA3's own depth confidence on HiRoom and on the pooled set:
  lower Spearman everywhere except DTU-64, and higher AURC except on DTU-64.
- The pooled AUROC > 15° rests on 2 failing views and decides nothing.
- Its gains on DTU-64 and 7Scenes (> 5°) are discussed in §4.5 and §5.

### 4.2 B. Pose source (Sec. 6; depth identical in every row, only the cameras differ)

AUC@3 / AUC@30 / F1 without poses, points. [paper] = DA3-Small in Tab. 2 (DTU = full DTU; ours =
DTU-64, a subset).

| Variant | HiRoom | 7Scenes | DTU-64 |
|---|---|---|---|
| [paper] DA3-Small, Tab. 2 | 9.5 / 75.2 / – | 14.0 / 78.7 / – | 30.6 / 91.2 |
| camera head (original, API default) [official] | 9.7 / 75.2 / 18.3 | 14.6 / 78.2 / 38.9 | 30.8 / 91.2 |
| ray map, official RANSAC (original option) | 10.0 / 76.6 / 18.7 | 15.8 / 78.5 / 39.9 | 26.9 / 90.2 |
| ray map, our DLT | 6.1 / 72.2 / – | 12.2 / 77.7 / – | 4.9 / 79.9 |
| Self-Audit per-view choice (ray used on % of views) | 10.4 / 76.0 / 19.2 (71%) | 14.9 / 78.1 / 39.4 (36%) | 27.0 / 90.2 (65%) |
| Self-Audit per-view fusion | 10.8 / 76.3 / 18.6 | 15.8 / 78.6 / 39.5 | 30.1 / 91.0 |
| oracle choice (uses GT, upper bound) | 11.2 / 77.6 / – | 16.9 / 79.2 / – | 33.2 / 91.5 |
| DA3-Base | not run | | |

**Reproduction:** the camera head reproduces Tab. 2 within 0.6 points on all six AUC values.

**Our DLT solver:** far worse than the official RANSAC solver (DTU-64 AUC@3 4.9 vs 26.9), which
confirms the smoke test. It is not used for any headline number.

### 4.3 C. Depth uncertainty (log-depth intervals)

| Dataset | Method | coverage@50% (\|error\|) | coverage@90% (\|error\|) | NLL ↓ |
|---|---|---|---|---|
| HiRoom (30) | DA3 conf + GT calibration from the other datasets | 0.811 (0.311) | 0.967 (0.067) | −1.09 |
| HiRoom (30) | Self-Audit triple collocation (no GT) | 0.466 (0.125) | 0.791 (0.123) | −0.30 |
| HiRoom (30) | upper bound: per-scene GT fit | 0.521 (0.063) | 0.868 (0.035) | −0.89 |
| 7Scenes (7) | DA3 conf + GT calibration from the other datasets | 0.503 (0.040) | 0.812 (0.088) | 0.16 |
| 7Scenes (7) | Self-Audit triple collocation (no GT) | 0.343 (0.157) | 0.659 (0.241) | 3.75 |
| 7Scenes (7) | upper bound: per-scene GT fit | 0.665 (0.165) | 0.907 (0.020) | −0.78 |
| All (37) | DA3 conf + GT calibration from the other datasets | 0.752 (0.259) | 0.938 (0.071) | −0.85 |
| All (37) | Self-Audit triple collocation (no GT) | 0.443 (0.131) | 0.766 (0.146) | 0.47 |
| All (37) | upper bound: per-scene GT fit | 0.548 (0.082) | 0.876 (0.032) | −0.87 |

AUSE of the DA3 confidence ranking (the same for every method): 0.373 HiRoom, 0.347 7Scenes.

**Reading:** triple collocation without GT gives intervals that are **too narrow**: 90% intervals cover
77% of the points, and on 7Scenes 66%. Its NLL is worse than the GT-calibrated confidence on both datasets.

### 4.4 Gates

| Gate | DA3-Small | Value | DA3-Base |
|---|---|---|---|
| G1 detector signals | **n.a.** | Gross failures (> 15°) only in HiRoom (2 views): 1 dataset, gate needs ≥ 2. On HiRoom: gap_rot_deg ρ = 0.54, AUROC 1.00; pinhole_resid_deg ρ = 0.51, AUROC 0.96 (2 positives). | not run |
| G2 pose-source choice | PASS (2/3) | 7Scenes FAIL (oracle − best single +1.1, fusion ±0.0). DTU-64 PASS only via oracle headroom (+2.4; fusion −0.8). HiRoom PASS via fusion (+0.8 over the best single source). | not run |
| G3 GT-free calibration | **FAIL** | 55% of 236 confidence bins within [0.7, 1.4] (needs ≥ 75%); median ratio 0.83 | not run |
| G4 E_c residual | **FAIL** | audit AUROC (> 15°) 0.971 with vs 0.944 without the E_c signals, +0.027 (needs ≥ +0.03); 2 positives | not run |

**Decision:** two required capabilities fail: the GT-free calibration (G3) and the added value of
the E_c residual (G4). The detector gate (G1) cannot be decided on this benchmark. G2 passes only
through the oracle branch on DTU-64, which measures headroom, not what the audit achieves. **The
Self-Audit is not adopted as an enhancement.**

### 4.5 Paired statistics (post-hoc, not pre-registered)

Computed after the results were seen, with `scripts/self_audit_posthoc_stats.py` (it reuses the
tests of `da3.lora_stats`). Full table: [posthoc_stats.md](figures/self_audit/full_da3-small/posthoc_stats.md).
- Unit = scene, paired with the camera head; differences in points.
- 95% scene bootstrap (10k resamples, stratified when pooled).
- Two-sided sign-flip test (exact for ≤ 16 scenes); Holm across the three datasets.
- Pooled = equal weight per dataset.
- Read every p-value as exploratory.

| Variant − camera head | Pooled [95% CI] | HiRoom (Holm p) | 7Scenes (Holm p) | DTU-64 (Holm p) |
|---|---|---|---|---|
| fusion, AUC@3 | +0.55 [−0.17, +1.25] | **+1.18 (0.021)** | +1.21 (0.094) | −0.75 (0.415) |
| fusion, AUC@30 | **+0.43 [+0.22, +0.64]**, p = 0.001 | **+1.11 (< 0.001)** | +0.36 (0.343) | −0.19 (0.343) |
| fusion, F1 | +0.44 [−0.59, +1.57] | +0.26 (1.0) | +0.62 (1.0) | – |
| choice, AUC@3 | −0.91 [−2.02, +0.08] | +0.74 (0.343) | +0.31 (0.719) | **−3.78 (0.045)** |
| choice, AUC@30 | −0.10 [−0.45, +0.24] | +0.76 (0.129) | −0.10 (0.734) | **−0.96 (0.010)** |
| ray (official), AUC@30 | +0.22 [−0.21, +0.67] | **+1.35 (0.031)** | +0.30 (0.438) | **−1.00 (0.012)** |
| oracle choice, AUC@3 | **+2.08 [+1.28, +2.91]**, p < 0.001 | **+1.55 (0.004)** | +2.33 (0.109) | **+2.36 (0.004)** |

Failure detection, AUROC Self-Audit − DA3 confidence, scene-cluster bootstrap:

| Error > 5° | HiRoom | 7Scenes | DTU-64 | All |
|---|---|---|---|---|
| rotation error | −0.051 [−0.118, +0.027] | +0.042 [−0.080, +0.114] | +0.173 [+0.023, +0.358] (5 positives) | −0.042 [−0.118, +0.037] |
| max(RRA, RTA) (the report's per-view error) | −0.075 [−0.155, +0.010] | −0.093 [−0.296, +0.081] | −0.004 [−0.101, +0.095] | −0.113 [−0.244, +0.014] |

## 5. Discussion

- **Why fusion helps on HiRoom and 7Scenes but not on DTU-64.**
  - The gain follows how often the ray-map pose beats the camera head: 54% of views on HiRoom, 57% on
    7Scenes, **35% on DTU-64** (`per_view.csv`, `err_ray < err_head`).
  - The audit is fitted leave-one-dataset-out. The model applied to DTU-64 was trained on HiRoom +
    7Scenes, where the ray wins slightly more often than not, so it leans on the ray: per-view choice
    uses the ray on 65% of DTU-64 views and loses 3.8 AUC@3.
  - Fusion hedges between the two poses and loses less.
  - The information exists on DTU-64 (the oracle gains +2.4 there, 92% of scenes improve), but the
    signals do not transfer across datasets. DTU-64 also has the smallest head–ray disagreement
    (median 0.82° vs 1.13° on HiRoom), so the main signal is weakest exactly there.
  - Why the ray is worse on object-centric DTU-64 is not tested.
- **Why the detector looks better on DTU-64 (and 7Scenes) at > 5°.**
  - DA3's depth confidence is a weak signal for camera errors on DTU-64 (AUROC 0.663): it measures
    depth quality. The audit's head-vs-ray signals measure the camera directly.
  - With 5 failing views, though, the interval is wide. It is one of 12 post-hoc comparisons, so one
    interval just excluding 0 is about what chance alone gives.
  - With the report's own per-view error (max of RRA and RTA), the audit is never better. On 7Scenes
    above 15° it is worse (−0.28, all failures in `stairs`).
- **The benchmark limits any detector claim.** DA3-Small fails grossly on only 2 of 1,827 views of these
  datasets, so G1, G4 and every AUROC > 15° have almost no positives. A test of failure detection needs
  data where DA3 actually fails (ETH3D, low overlap, distractors). That would be a new study, not a
  rescue of this one.
- **Which signals carry the information:** see `audit_coefficients.png`. Pooled, the single strongest
  signals are the ray-origin spread (Spearman 0.56), head–ray centre gap (0.40), pinhole residual
  (0.40) and E_c ray change (0.39). All are only moderately correlated with the error, and their sum
  (the audit) does not beat the depth confidence.
- **Calibration:** triple collocation underestimates the error (median σ ratio 0.83, intervals too
  narrow). One plausible cause is that it cannot see errors shared by all views (§6). This run does not
  separate that cause from others.

### Measured findings kept from #1

- Pose fusion of head and ray, a small but significant gain on HiRoom.
- Oracle headroom of ≈ 2 AUC@3 from choosing the pose source per view.
- Head vs ray quality is dataset-dependent (ray better on HiRoom AUC@30, worse on DTU-64).
- Our DLT ray solver is much worse than the official RANSAC.
- The released DA3-Small reproduces Tab. 2 on HiRoom, 7Scenes and DTU-64.

## 6. Limitations and honest claims

- **Shared backbone.** Head and ray are predicted from the same features. Failures where both are
  wrong in the same way (symmetric or low-overlap scenes) are invisible to the head–ray gap; the
  reprojection and E_c signals are partly independent.
- **Triple collocation cannot see errors shared by all views** (global scale drift, bending). It
  also absorbs camera errors into the depth σ.
- **7Scenes GT depth** is Kinect depth that is not registered to the RGB camera, so per-pixel depth
  errors include that offset. HiRoom (synthetic) is the clean case for C.
- **Small fitting set.** The audit model is trained on three datasets. It is fitted
  leave-one-dataset-out, so every reported number is out-of-dataset. With only two training datasets
  per fold, it does not transfer to a dataset where the head / ray balance differs (DTU-64, §5).
- **Almost no gross failures.** 2 of 1,827 views exceed 15°, so G1, G4 and every AUROC > 15° rest on
  almost no positives. Failure detection is effectively tested only at > 5° (96 views).
- **No statistical plan was fixed before the run.** The gates are point thresholds. The paired tests of
  §4.5 were added after the results were seen and are exploratory. Future enhancements fix their tests
  first (as #2, #3 and #4 do).
- **DA3-Small only.** DA3-Base was not run (status line).
- **3 of the 5 benchmark datasets (ETH3D and ScanNet++ not evaluated), because of compute.**
  - **Measured cost** on Kaggle (one T4, 4 CPU cores, DA3-Small, full run of 2026-11-26): 2 h 44 min
    for HiRoom + 7Scenes + DTU-64. That is 10 min of model inference, then CPU-bound scoring: 32 min
    for the original DA3, ~30 min for each of the three reconstruction replays of the Self-Audit
    variants.
  - **Cost of the missing datasets:** ETH3D (15 GB) and ScanNet++ (11 GB) do not fit in the same
    session's disk next to the others. Each would need its own session per model, with the same
    four reconstruction scorings: at least four more multi-hour T4 sessions for DA3-Small and
    DA3-Base.
  - **Why that did not fit:** this was not possible within the project deadline and the weekly
    Kaggle GPU quota, with long T4 queues on Kaggle and Colab during the project.
  - **What the omission does and does not mean:** it is a budget decision, not a technical limit.
    The same notebook runs them unchanged (`DATASETS = ["eth3d"]`, then `["scannetpp"]`). The
    conclusions hold for HiRoom, 7Scenes and DTU-64; how far they generalise to ETH3D (large
    outdoor and indoor scenes) and ScanNet++ is untested.
- **May claim** (not found in the literature, report §3.4):
  - DA3-specific redundancy signals: head-vs-ray gap, ray-origin spread, pinhole residual, E_c
    fixed-point residual;
  - per-view head/ray pose choice and fusion;
  - per-scene GT-free triple-collocation calibration;
  - the first reliability audit of DA3.
- **Must cite, not claim:**
  - trained reliability heads (GeoCond);
  - distractor rejection (RobustVGGT);
  - perturbation variance (ReVar3R);
  - GT-fitted calibration audits (arXiv 2608.29705);
  - the ray-to-camera solver (official RANSAC, Cameras-as-Rays).

## 7. Reproduce

Notebook `05_self_audit` on Kaggle (GPU); see [docs/ENHANCEMENTS_RUNBOOK.md](../docs/ENHANCEMENTS_RUNBOOK.md). The two commands it runs per model:

```
python scripts/eval_bench.py --official-src <official>/src --bench-root /tmp/da3bench --work-root <work> \
    --weights official:da3-small --datasets hiroom 7scenes dtu64 --modes pose recon_unposed \
    --tag sa_da3-small_hiroom-7scenes-dtu64 --enhancement baseline --variant head --dump-audit \
    --results-root <out>/results
python scripts/self_audit_eval.py --official-src <official>/src --bench-root /tmp/da3bench --work-root <work> \
    --baseline-tag sa_da3-small_hiroom-7scenes-dtu64 --weights official:da3-small \
    --datasets hiroom 7scenes dtu64 --results-root <out>/results --out-dir <out>/sa_da3-small_hiroom-7scenes-dtu64
```
