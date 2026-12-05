# Enhancements runbook (Kaggle)

How to run the enhancement notebooks, save their results, and compare the original DA3 with all
enhancements. The enhancements, their novelty check and the plan are in
[da3_enhancement_report.md](da3_enhancement_report.md).

| Notebook | What it does | Accelerator |
|---|---|---|
| `05_self_audit` | Enhancement #1, DA3 Self-Audit: original DA3 vs DA3 + Self-Audit | GPU (one pass per model), the rest CPU |
| `05_self_audit_colab` | the same, on Google Colab (§2b) | Colab GPU (T4 → L4 → A100 → G4) |
| `06_foveated` | Enhancement #2, Foveated DA3: mixed per-view resolutions in one pass (view level + region zoom) | GPU; region zoom in its own session |
| `07_lora` (+ `07_lora_colab`) | Enhancement #3 platform, part 0: LoRA checks on the GPU, KITTI conversion, E3 go/no-go, fountain reference (§3b) | GPU |
| `09_compare_all` | original DA3 vs every enhancement, from the saved result records | None (CPU) |
| `10_lens` | Enhancement #4, lens-consistent DA3: mixed-lens Sec. 6 protocol (5 arms), gates L0–L4, photo demo (§3c) | GPU T4 ×2 (one works); TSDF scoring on CPU |

## 1. How results are stored (the contract every enhancement follows)

Every run, original or enhanced, writes one **standard result record** (JSON, schema
`da3-result/1`, see `src/da3/compare/schema.py`):

```
experiments/results/<enhancement>/<tag>.json
  enhancement  "baseline" | "self_audit" | "foveated" | "pose_distill" | "lens"
  variant      e.g. "head" (API default), "ray_official", "audit_fuse", "head_res336", "fov25_504-252", "canon_self"
  weights, setting ([official] / [reduced-scale]), protocol (datasets, scenes, max frames, optional input:
               "lens:zoom=2,fraction=0.3" = the mixed-lens protocol of 10_lens, never paired with plain Sec. 6)
  sec6         paper-protocol means from the released harness (pose AUC, F1 / Chamfer)
  extra        enhancement-specific metric groups
  baseline_tag the original-DA3 run it is compared with
```

- `scripts/eval_bench.py` writes a record for every benchmark run; `--enhancement` and `--variant`
  label it.
- An enhancement adds its own metrics in `extra`.
- `da3.compare` only compares records with the **same weights, datasets, scenes and frame
  sampling**, so every difference shown is measured under one protocol.
- The reference row of each group is the original DA3 with its API default: enhancement
  `baseline`, variant `head`.

## 2. Run `05_self_audit`

1. **Push the repo** (the notebook clones `main`), then import `notebooks/05_self_audit.ipynb` on
   Kaggle.
2. **Settings:** Accelerator = GPU (T4 or P100), Internet = on.
3. **Configuration cell:** the default is a quick end-to-end check (`MAX_SCENES = 2`,
   `MODELS = ["da3-small"]`). For the real numbers set `MAX_SCENES = 0` and run **one model per
   session**: `["da3-small"]`, then `["da3-base"]`, so each run stays well inside Kaggle's 12-hour
   limit.
   - `DATASETS = ["hiroom", "7scenes", "dtu64"]`. ETH3D (15 GB) and ScanNet++ (11 GB) belong in a
     separate session, because of disk space.
   - `WORK` (harness exports + dumps) is in `/tmp`, so it does not count against the 20 GB output
     limit.
   - Only the three main pose variants (`ray_official`, `audit_select`, `audit_fuse`) are also
     scored on reconstruction (TSDF, slow). `ray_dlt` and the oracle get pose metrics only.
4. **Save Version → Save & Run All.** The notebook runs these steps:
   1. **Original DA3 on the paper protocol + dump (GPU).** The released harness with camera-head
      poses. `--dump-audit` also saves the official RANSAC ray poses, our DLT ray poses, a pooled
      ray map, and one extra E_c pass per scene. The exported depth and poses are unchanged.
   2. **Analysis (CPU).**
      - Self-Audit signals, per-view GT errors, and the audit model fitted leave-one-dataset-out.
      - Failure detection (A) and depth uncertainty (C).
      - Pose variants (B), written with the same depth and scored by the harness (`--eval-only`).
   3. **Results.** Summary tables (original vs Self-Audit), Sec. 6 difference plots,
      risk–coverage curves, depth-interval reliability, triple-collocation vs GT σ, audit
      coefficients, example flagged views.
   4. **Go/no-go gates** from the report (§4.2), printed as PASS / FAIL.
5. **Splitting GPU and CPU work (optional).** To save GPU quota:
   1. Run with `PHASE = "infer"` and `WORK = "/kaggle/working/eval_self_audit"` on GPU, so the dump
      is saved with the version.
   2. Then start a CPU session with `PHASE = "analyse"` and
      `RESUME_FROM = "/kaggle/input/<that version>"` (attach it as input first).
   3. The analysis downloads DA3-BENCH again, because the harness needs the GT meshes.

**Open3D and the reconstruction scores (both platforms).**
- Kaggle and Colab now run Python 3.13, which only gets Open3D 0.20.0. Its TSDF fusion returns empty
  meshes, a known bug ([isl-org/Open3D#7592](https://github.com/isl-org/Open3D/issues/7592)); the
  working 0.19.0 only exists up to Python 3.12.
- The notebooks check this. When TSDF is broken, they install a small **Python 3.12 side
  environment** with Open3D 0.19.0 (CPU only, a few minutes, `/tmp/py312`) and split each benchmark
  run in two:
  1. DA3 runs on the GPU in the notebook's Python (`eval_bench.py --infer-only`, which writes the
     exports and the Self-Audit dump);
  2. the scoring, including TSDF and F1 / Chamfer, and the Self-Audit analysis run in Python 3.12
     (`--eval-only`, `self_audit_eval.py`).

  The results are the same as with a working Open3D.
- Only if the side environment fails as well do the runs fall back to **pose only** (`--modes pose`,
  AUC without F1); the cell output says so.
- Failure detection (A), depth uncertainty (C) and pose accuracy (B, AUC) don't use Open3D and are
  complete in every case.

## 2b. Run 05 on Google Colab instead (`05_self_audit_colab`)

Use it when the Kaggle GPU queue is too long. Same scripts, same results, same record format, so
its records go into `experiments/results/` and appear in 09 like the Kaggle ones.

1. **Push the repo**, then on colab.research.google.com: **File → Upload notebook** →
   `notebooks/05_self_audit_colab.ipynb`.
2. **Runtime → Change runtime type** (you switch it by hand):
   - for `PHASE = "all"` / `"infer"`, the first GPU that connects, cheapest first:
     **T4 → L4 → A100 → G4**. Measured rates in March 2026 were about 1.2 / 1.7 / 5.4 / 8.7 compute
     units per hour; the real rate is under **Resources**. If one does not connect within a few
     minutes, pick the next. The first cell runs a small fp16 attention test on the GPU, so an
     unsupported GPU fails in seconds, not after the downloads;
   - **CPU** for `PHASE = "analyse"`;
   - not the TPUs (the code needs CUDA). H100 needs a higher Colab plan.

   Private repo: **key icon (Secrets)** → `GITHUB_TOKEN`, with **Notebook access** on.
3. **Runtime → Run all**, and allow Google Drive access. Results, figures and records go to
   `DRIVE_DIR` (default `MyDrive/DA3/self_audit_colab`). The last cell saves
   `self_audit_results.zip` there.
4. **Checkpoints (`CHECKPOINT = True`, the default).** Colab deletes `/content` when the
   connection drops. To survive that, the notebook saves the progress to Drive in the background
   (`SAVE_EVERY_MIN`, 5 min) and after every step:
   - the exports and dumps go to `DRIVE_DIR/eval_self_audit`, without the benchmark data;
   - the records, figures and summaries go to `DRIVE_DIR/self_audit`.

   **After a disconnect:** reconnect, change nothing, **Runtime → Run all**. The configuration cell
   restores the files and prints what is `DONE` and what is still `to do`:
   - the model step skips the scenes already saved (`eval_bench.py --skip-existing`);
   - the analysis skips every scoring whose record exists (the original DA3 and each variant;
     `self_audit_eval.py --resume`);
   - at most the scoring that was running at the disconnect is redone.

   Files are written atomically and checked when loaded, so a half-copied file is recomputed, never
   used. When a model is finished, its exports are deleted from Drive (`FREE_CHECKPOINT_WHEN_DONE`);
   its results stay. To avoid disconnects, keep the tab open and the computer awake, and turn off
   Chrome's Memory Saver for colab.research.google.com.
5. **Same order as on Kaggle:**
   - first the quick check (`MAX_SCENES = 2`, the default);
   - then `MAX_SCENES = 0`, **one model per session** (`["da3-small"]`, then `["da3-base"]`).
6. **Colab limits and compute units:**
   - The TSDF scoring runs on the CPU. `FUSION_WORKERS` is set from the runtime's cores and RAM
     (~6 GB each, at most 8). That gives 2 on a standard runtime (~12 GB RAM, 2 cores) and more
     on the bigger GPU runtimes. The worker count does not change the scores.
   - Compute units are charged for every hour the runtime is **connected**, even when it is idle:
     when a run ends, **Runtime → Disconnect and delete runtime**.
   - Full runs, one model per session, in one of two ways:
     - **Fastest:** `PHASE = "all"`. The model and all the scoring run in one session.
     - **Fewer units:** `PHASE = "infer"` on a GPU runtime (only the model), then `PHASE =
       "analyse"` on a CPU runtime. The checkpoint carries the exports over; the CPU session
       downloads the benchmark data again and does all the scoring.
   - The checkpoint needs a few GB of free Drive space per full model.
7. **GPU type and results.** The Self-Audit variants and the original DA3 come from the same model
   run, so the GPU type cannot favour either side. Across runs the GPU type changes only rounding
   (fp16 autocast on every GPU, fixed in `bench_adapter.py`); timings do depend on it, so note the
   GPU the first cell prints for each run.

## 3. Run `06_foveated`

Plan and novelty: [da3_enhancement_report.md](da3_enhancement_report.md) §4.3; write-up:
[reports/enhancement_2_foveated.md](../reports/enhancement_2_foveated.md). Five parts, chosen with
`RUN` in the configuration cell:

| Part | What | Time (T4) |
|---|---|---|
| 0 · routing check | equal resolutions must give outputs bit-identical to the original DA3; the notebook stops otherwise | ~5 min |
| 1 · probe (gates 1 and 3) | 3 × 16 views per scene, 8 focus at 504 px + 8 context at 252 / 280 px, vs uniform resolutions, the focus views alone and an A/A run | ~1 h |
| 2 · large-view protocol | 100–1000 views per pass on all 7 7Scenes sequences: time (repeated), memory, out-of-memory, focus-view accuracy | ~1.5 h (DA3-Small) |
| 3 · Sec. 6 protocol | released harness with uniform (504 / 336 / 252) and foveated runs, plus the per-view analysis with paired CIs | 3–6 h with TSDF; ~1 h with `SEC6_MODES = ["pose"]` |
| 4 · region zoom (gate 2) | virtual zoom cameras on the full-resolution photos of 11 ETH3D scenes; oracle, random and texture regions | ~1.5 h + 15 GB download |

**Statistics are pre-registered**
([FOVEATED_ANALYSIS_PLAN.md](FOVEATED_ANALYSIS_PLAN.md), constants in
`configs/foveated_analysis.yaml`):
- every gate is PASS / FAIL / INCONCLUSIVE, read off a 95% scene-bootstrap CI, with the margins at
  which the decision would change;
- the margin is the report's 3%, raised only by the noise floor of a treatment-blind A/A run and
  capped at 6%.

**Do not edit the plan after the runs.** The analysis compares the plan's SHA-256 with the one each
part was run under, and prints a warning if they differ.

1. **Push the repo**, import `notebooks/06_foveated.ipynb` on Kaggle. Accelerator = GPU (T4 or
   P100), Internet = on.
2. **Quick end-to-end check first:** `MAX_SCENES = 2`, `SCALING_VIEWS = [100, 250]`,
   `SEC6_MODES = ["pose"]`. Results are tagged `_limited2` and are not reportable.
3. **Session 1 (view level):** the defaults (`RUN` with `zoom: False`, `MAX_SCENES = 0`).
   **Save Version → Save & Run All.**
   - If the session stops early, attach its output and set
     `RESUME_FROM = ["/kaggle/input/<version>/foveated"]`: finished parts and Sec. 6 runs are skipped.
   - Every Sec. 6 run goes through `scripts/eval_bench.py` (`--process-res` + `--meter` for uniform
     rows, `--foveated` for mixed rows) and writes a standard record; the reference row is the
     original DA3 (504 px, camera-head poses). Its exports (~2 GB) are deleted after the per-view
     analysis unless `KEEP_EXPORTS = True`.
4. **Session 2 (region zoom):** `RUN = {"parity": False, "probe": False, "scaling": False,
   "sec6": False, "zoom": True}` and `RESUME_FROM = [<session 1 output>]`. It downloads ETH3D
   (15 GB) to `/tmp` and extracts only the 5 scenes' photos and the GT depth of the source views.
   The final analysis cell then reports every part.
5. **Outputs** in `/kaggle/working/foveated/` (zipped as `foveated_results.zip`):
   - `summary.md` and `gates.json`;
   - figures: `gates_*.png` (decision figure), `probe_*.png`, `sec6_*.png`, `scaling_*.png`,
     `gates_zoom_*.png`, `zoom_*/zoom_examples.png`;
   - one JSON per part;
   - `results/` with the records: `baseline/` for the uniform rows, `foveated/` for the rest.

Gates (printed and in `gates.json`):
- G0 routing parity;
- G1 uniform-resolution curve (G1a headroom, G1b context informative);
- G3 cross-scale probe: primary, then secondary, robustness and the rescue, each labelled;
- G2 region zoom: oracle (primary), random and texture (secondary).

## 3b. Run `07_lora` / `07_lora_colab` (enhancement #3: LoRA, E3)

Plan: [LORA.md](LORA.md); statistics: [LORA_ANALYSIS_PLAN.md](LORA_ANALYSIS_PLAN.md) (plan v2). Parts
A-I, chosen with `RUN`; every part, training run and Sec. 6 scene is skipped when its result exists.

| Part | What |
|---|---|
| A | unit tests + LoRA off / B = 0 bit-identical with the released weights on the GPU + measured memory and s/step |
| B | KITTI raw -> canonical drives + `split.json` (only the split's drives are converted; Eigen test drives never train) |
| C | go/no-go on the validation drives (posed vs unposed DA3) |
| D | fountain reference reconstruction (released) |
| E | training: `e3`, `pose_only`, `own_output` × seeds 0, 1 (only after GO, or `IGNORE_GONOGO = True`, logged) |
| F | held-out KITTI test drives: released + every adapter |
| G | Sec. 6 no-regression (HiRoom, 7Scenes, DTU-64), released + E3 adapters; off by default, `SEC6_RUNS` splits it |
| H | fountain: every adapter + the snapshots of `SNAPSHOT_RUN`; differences, side-by-side video, aligned PLYs |
| I | pre-registered analysis -> `lora/analysis/summary.md` + result records |

1. **KITTI:** register at cvlibs.net (KITTI → Raw Data) and accept the terms. With
   `KITTI_RAW = "download"` (default, Internet on) part B fetches only the drives of the
   pre-registered split from the KITTI servers (`scripts/download_kitti.py`: Eigen test drives for the
   test set, Eigen train drives for train / val, zips > 4 GB excluded by rule, only image_02 / oxts /
   velodyne kept). Public Kaggle "KITTI" datasets checked on 2026-11-25 have no `oxts` (no poses):
   not usable.
2. **Session 1 (Kaggle, GPU, Internet on):** set `FOUNTAIN`; defaults run A-F, H, I.
   Training stops cleanly before the 12-h limit (`SESSION_H`).
3. **Session 2:** attach session 1's output and set `RESUME_FROM`; set `RUN["sec6"] = True` and split
   `SEC6_RUNS` between Kaggle and Colab (e.g. `["released"]` / `["e3_s0", "e3_s1"]`; Colab: copy the
   `lora` folder to Drive and set `RESUME_FROM`). Then run I again with all records present.
4. **Colab:** same checkpoint system as `05_self_audit_colab` (Drive, autosave, Run all after a
   disconnect); an interrupted training run continues from its last checkpoint (every 100 steps).
5. **Save:** `lora_results.zip`; copy `lora/results/*` into `experiments/results/` (sub-folders
   `baseline/`, `lora/`) and commit. Send `lora_check.json`, `gonogo_*.md`, `kitti_test_*.md`,
   `analysis/summary.md`, `fountain/compare_*/compare.md`.

## 3c. Run `10_lens` (enhancement #4: lens-consistent DA3)

Plan, hypothesis, novelty and the pre-registered gates: [LENS.md](LENS.md) (constants in
`configs/lens_analysis.yaml`, do not edit after the runs). Write-up: [reports/enhancement_4_lens.md](../reports/enhancement_4_lens.md).

1. **Push the repo**, import `notebooks/10_lens.ipynb`, **Accelerator = GPU T4 ×2**, Internet on. Optional: upload the
   photo set (original files, with EXIF; capture recipe in LENS.md §8) as a private Kaggle dataset, attach it and set
   `PHOTOS`.
2. **Session 1, quick check:** `MAX_SCENES = 2` (labelled "limited"). Parts 0 (unit tests + GPU parity = gate L0; the
   notebook stops if they fail), 1 (primary protocol, 5 arms), 2 (secondary, pose only), 3 (gates), 4 (photo demo).
   ~30–45 min. Send `lens/summary.md` and `lens/parity_*.json`.
3. **Session 2, real numbers:** `MAX_SCENES = 0` (DA3-Small). ~3.5–4 h. Inference runs two arms at a time (one per
   T4, ~6 min per pair); the TSDF scoring is CPU-bound (~40–60 min per arm) and dominates. The F1 is computed only for
   `RECON_ARMS` (unzoomed, native, canon_self): it is descriptive, and no gate uses it. `FUSION_WORKERS` comes from
   the RAM (2 on Kaggle): with 4, the 7Scenes fusion ran out of memory (exit -9, LENS.md §10). If it stops, attach the
   output and set `RESUME_FROM`: finished arms (`views_*.json` present) are skipped; an unfinished arm starts again
   (its exports were in `/tmp`). DA3-Base: a further session with `MODELS = ["da3-base"]`.
3b. **Session 3, plan v2** (`configs/lens_analysis_v2.yaml`, docs/LENS.md §13): attach the v1 output, set `RESUME_FROM`, run with
   `RUN["v2"] = True` and the other parts off except `tests` / `parity` (the parity re-runs because v1's has no D1 arm).
   - **Runs:** padded P1 on three fresh protocols (confirmation), and D1 nested detail views on z2_f30 / z3_f30. The
     v1 runs of native and unpadded P1 are reused.
   - **Time:** about 45 min, pose only.
   - **Send:** `lens/v2/summary_v2.md` and `gates_v2.json`.
3c. **Session 4, plan v3: D1 control** (`configs/lens_analysis_v3.yaml`, LENS.md §10 / §13).
   - **Setup:** attach the **v2 output** and set `RESUME_FROM`. `MAX_SCENES = 0`.
   - **Switches:** `RUN["v3"] = True`, plus `tests` and `parity` (the parity re-runs for the new arm); everything else off.
   - **Runs:** one new arm, `nestlow_oracle` on z2_f30. The v2 runs are reused.
   - **Time:** ~15 min on one T4, plus ~10 min of checks and data.
   - **Send:** `lens/v3/summary_v3.md` and `gates_v3.json`.
3d. **Photo demo only** (your own photos, no benchmark).
   - **Photos:** upload them as a private Kaggle dataset. Use the original JPGs with EXIF: HEIC files are skipped, and
     photos sent through messaging apps lose the focal length. Set `PHOTOS` to the folder.
   - **Switches:** `RUN = {"tests": True, "parity": False, "primary": False, "secondary": False, "analyse": False,
     "v2": False, "v3": False, "demo": True}`.
   - **Models:** `DEMO_MODELS = ["da3-base"]`, optionally `"da3-large"` (non-commercial licence, not parity-checked).
     `RESUME_FROM = ""`.
   - **What runs:** an EXIF check first (`--plan-only`: lenses, zoom per photo, which photos D1 refines, warnings).
     Then COLMAP (pseudo ground truth) and, per model, the four arms released / orient / lens / detail, all with the
     same model. ~15 min per model.
   - **Download:** `lens_results.zip`. It contains `lens/demo/<model>/compare/` (summary, figures) and the Blender
     packages `lens/demo/<model>/{released,orient,lens,detail,lens_k,detail_k}.zip`. Send `compare/summary.md` and the
     run log.
   - **Blender:** unzip each package into its own folder first. `blender_import.py` and `blender_turntable.py` are
     inside every package, not next to it. Then in Blender: Scripting → Open → `blender_import.py` from that folder →
     Run Script.
4. **What the gates mean:** L1 FAIL = DA3 is already lens-consistent: P1 is not needed and that is the result (report
   it as such, it is still a finding about DA3). L1 PASS + L3 PASS = P1 fixes a real failure of the released model.
   INCONCLUSIVE is reported as INCONCLUSIVE.
5. **Save:** `lens_results.zip` (summaries, figures, per-view JSON, records); copy `lens/results/*` into
   `experiments/results/` (sub-folders `baseline/`, `lens/`) and commit. The photo-demo Blender packages are separate
   zips under `lens/demo/<model>/`.

## 3d. Run `11_zoomnest` (enhancement #5: ZoomNest)

Plan, arms, gates, real-photo criteria: [ZOOMNEST.md](ZOOMNEST.md). The constants (`configs/zoomnest_analysis.yaml`) are
**frozen**; the notebook prints the config's SHA-256, which must read `e6506c9aacd6`.

1. **Push the repo**, import `notebooks/11_zoomnest.ipynb`, **Accelerator = GPU T4 ×2**, Internet on. **After every
   push, import the notebook again** (File > Import Notebook): the repo is cloned fresh, but the cells are not. The
   configuration cell stops if its cells do not match the repo's (`NB_VERSION`).
2. **Session 1: checks, data, plans** (this version of the notebook). Run all with the defaults.
   - **Runs:** unit tests, gate Z0 on the GPU (`parity_da3-small.json`), the downloads, `inspect` and one frozen plan
     per dataset (`plan_hiroom.json`, `plan_dtu.json`, `plan_eth3d.json`).
   - **Disk:** HiRoom and DTU are extracted. The ETH3D zip (15 GB) stays in `/tmp/zips`, because its ~100 MB GT depth
     maps are read from it. If `/tmp` is too small, drop `"eth3d"` from `DATASETS` and run it in a session of its own.
   - **Send:** `zoomnest/parity_da3-small.json`, `zoomnest/inspect.json` and the plan summary printed at the end of
     part 1.
   - **Keep:** the output (`zoomnest_results.zip`). The plans are the fixed input of every later session (attach it
     and set `RESUME_FROM`), and they are never re-generated.
3. **Session 2: gates.** Attach the latest earlier output (after the first attempt of 2026-11-30: that run's output,
   which holds the v2 plans), set `RESUME_FROM`, run all with the defaults.
   - **Runs:**
     - Z0 again with the level-2 margin fix (`parity_da3-small_v2.json`, `parity_da3-base_v2.json`; skipped when present);
     - the plans as protocol v2 (generated once, then never again);
     - part 1b: a smoke run, every arm and every step on the first scene of each dataset (`zoomnest/smoke`, ~30 min,
       never read by the gates). It stops the notebook on a crash or a missing ROI metric; send its output then;
     - part 2: Z1 on ETH3D + HiRoom. **Z1 FAIL stops every further gate arm**, as pre-registered (the session goes on
       to part 4c and saves);
     - part 3: every DA3-Small arm on ETH3D / HiRoom / DTU;
     - part 4: DA3-Base `released` + `zoomnest`;
     - part 4c: the post-hoc diagnostic (ZOOMNEST.md §14, 2026-12-02): `zoomnest_gtcam` again on HiRoom + ETH3D
       under its own tag, `views --diag`, then `diagnose` -> `zoomnest/diag/diagnostic.md`. It also runs after a Z1
       FAIL; no gate reads it;
     - part 5: the gates.
   - **Another account** (e.g. a project partner with their own GPU quota): they import the notebook from the repo,
     attach the latest output (Notebook Output Files of a shared notebook, or the zip uploaded as a private Dataset),
     set `RESUME_FROM` to it, and run with Save Version -> Save & Run All (Commit).
   - **Time:** more than one Kaggle session (12 h each). The notebook stops itself at 11 h (`STOP_H`), because Kaggle
     keeps no output from a session it cancels at 12 h. It ends with "NOT FINISHED" and saves normally. Then attach
     that version's output, set `RESUME_FROM` to it and Run All again; finished arms (`views_*.json`) are skipped.
     Repeat until the last cell prints the gates. Arms run by importance: Z1, Z2-Z4, Z5, then the descriptive arms.
   - **Send:** `zoomnest/summary.md`, `zoomnest/gates.json`, `zoomnest/diag/diagnostic.md` and `zoomnest/timing.json`.
     Copy `zoomnest/results/*` into `experiments/results/` and commit.
4. **Later:** the Fountain_Zoom photo demo (R1–R4) arrives with the next version of the notebook.

## 3e. Run `12_zoom_gs` and `13_zoom_mvs` (demos 3a / 3b after #5; not enhancements)

What they test and what can be claimed: [ZOOM_DETAIL.md](ZOOM_DETAIL.md). Both use the Fountain_Zoom photos and the
hold-out fixed on 2026-11-30 (IMG_4877 / IMG_4883 at 2×, plus their 0.5× partners). They are independent: run them at
the same time.

1. **Setup.** Push the repo, then for each notebook:
   - import `notebooks/12_zoom_gs.ipynb` or `notebooks/13_zoom_mvs.ipynb`;
   - Accelerator = **GPU T4 ×2**, Internet on;
   - Add Input: the Fountain_Zoom photo dataset. `PHOTOS = ""` finds the folder that holds IMG_4877.

   If Kaggle refuses a second GPU session on one account, the project partner runs the other notebook on their
   account. After every push, import the notebooks again: the `NB_VERSION` check stops cells that do not match the repo.
2. **Run.** Save Version → Save & Run All (Commit). Defaults:
   - **12:** DA3-Large `orient`, 15k steps, arms `gs_da3`, `gs_da3_nozoom`, `gs_colmap`, `da3_points`, then a video.
     About 2.5–3.5 h; the first ~10 min compile gsplat's CUDA kernels.
   - **13:** DA3-Large `orient`, PatchMatch at 1600 px, arms `mvs`, `mvs_nozoom`, `da3`, `da3_nozoom`. About 1.5–2 h.
     If `pycolmap-cuda12` has no CUDA build for Python 3.13, the notebook builds a Python 3.12 side environment for
     COLMAP by itself (~3 min).
3. **If a session stops.** Each notebook stops itself at 11 h (`STOP_H`) and saves. A failed step is reported with its
   log tail; the steps that need it are skipped and the others go on. To resume: attach that version's output, set
   `RESUME_FROM` and Run All; finished steps are skipped.
4. **Send:**
   - `zoom_gs_results.zip` and `zoom_mvs_results.zip`: summaries, panels, per-view scores, `train.json` / `dense.json`,
     logs;
   - for a visual check, optionally: `zoom_gs/report/flythrough.mp4`, `zoom_mvs/report/aligned/*.ply`, or an arm's
     `gaussians.ply` (any 3DGS viewer).

   There are no `da3-result/1` records: these are demos, not Sec. 6 runs.
5. **Second sessions (2026-12-04).**
   - **12, exploratory arms**:
     - the arms:
       - ZOOM_DETAIL.md §5b: `gs_colmap_nozoom`, `gs_da3_po`, `gs_da3_nozoom_po`;
       - §5c: `gs_colmap_1x`, `gs_colmap_1x2x`, `gs_colmap_1xv2x` (no 0.5× photos; real vs virtual 2×).
     - re-import 12 (NB_VERSION `2026-12-04c`);
     - attach the latest earlier output and set `RESUME_FROM` to it;
     - Run All. Only the new jobs run:
       - on the CPU: the virtual 2× views (`zoom_detail.py virtual`), and SfM `nozoom` / `1x` / `1x2x` / `1xv2x`;
       - on the GPUs: 6 trainings;
       - then the report (all 10 arms, verdicts E1-E5) and the video.
     - About 2 h; about 1 h if a version-b session already finished the §5b arms.
     - `EXPLORATORY = False` gives the registered 4 arms only.
   - **13, MVS fix** (pycolmap 4.x `stereo_fusion` output type):
     - no re-import needed;
     - attach the first run's output and set `RESUME_FROM`;
     - Run All. PatchMatch and fusion run again (about 30 min on 2 GPUs), then the warp test with all 4 arms.
   - **13, third session: warp-test fix** (ZOOM_DETAIL.md §8 3b; the renderer drew MVS points as 1 px dots):
     - no re-import needed;
     - attach the **second** run's output (it holds the MVS clouds) and set `RESUME_FROM`;
     - Run All. Only the tests, the photo preparation and the scoring run (about 10 min).
     - `summary.md` now reports the solidity check, the per-pair table and the §5 verdicts.

## 3f. Run `14_far_zoom` (demo 3c: far photos + zoomed photos of details; not an enhancement)

What it tests, the capture checklist and the rules stated before the capture: [FAR_ZOOM.md](FAR_ZOOM.md).

1. **Photos.**
   - Sort the capture into `far/`, `zoom/<detail>/` and `reference/<detail>/` (FAR_ZOOM.md §4). Use original JPEGs
     with EXIF: never sent through a messaging app.
   - Upload the folder as a Kaggle dataset.
   - Record any removed photo in FAR_ZOOM.md §10 **before** the first run.
2. **Setup.**
   - Import `notebooks/14_far_zoom.ipynb`; Accelerator = **GPU T4 ×2**, Internet on.
   - Add Input: the dataset. `PHOTOS = ""` finds the folder that holds `far/` and `zoom/`.
   - After every push, import the notebook again: the `NB_VERSION` check stops cells that do not match the repo.
3. **Run.** Save Version → Save & Run All (Commit).
   - `PARTS = ["gs", "geom"]` runs everything in one session, about 5–7 h.
   - Two accounts in parallel: one copy with `["gs"]` (4 × 3DGS) and one with `["geom"]` (reference stereo, 3 × MVS,
     4 × DA3). Each redoes the shared SfM.
   - Look at the prepare cell first:
     - every photo's role, lens and EXIF lens model;
     - the test views (8 expected with 4 details);
     - the warnings: too few photos per lens, a detail without reference, more than 70 `farzoom` photos, 5× photos
       that are digital crops.
   - A photo in the wrong folder stops the run there.
4. **If a session stops.** The notebook stops itself at 11 h and saves. To resume: attach the output, set
   `RESUME_FROM`, Run All; finished steps are skipped. A failed step (e.g. `da3_farzoom_lens` out of GPU memory) is
   reported; the steps that need it are skipped and the others go on.
5. **Send** `far_zoom_results.zip`:
   - `report_gs/summary.md` (G1 / G2, far check), `report_geom/summary.md` (G3 / G4, checks V2–V4), their panels and
     JSON;
   - `photos.json`, `virtual.json`, logs.

   The PLY files stay in the output (`report_geom/regions/<detail>/*.ply` for MeshLab / Blender). There are no
   `da3-result/1` records: this is a demo.

## 4. Save the results (needed for 09)

- Download the zip from the notebook output: `self_audit_results.zip` (05) or
  `foveated_results.zip` (06). They contain the summaries, figures and a `results/` folder with
  the records.
- Copy `<…>/results/*` into the repo under **`experiments/results/`**, keeping the sub-folders
  (`baseline/`, `self_audit/`, `foveated/`). Commit them; they are small JSON files.
- Keep the figures you want in the write-up (e.g. under `reports/figures/self_audit/` or
  `reports/figures/foveated/`). Send me `summary.md` and the gate output, and I'll fill in
  [reports/enhancement_1_self_audit.md](../reports/enhancement_1_self_audit.md) /
  [reports/enhancement_2_foveated.md](../reports/enhancement_2_foveated.md).

## 5. Run `09_compare_all`

- Accelerator = None, Internet = on.
- It reads the committed records in `experiments/results/`, plus any attached notebook output that
  contains a `results/` folder.
- It writes `comparison.md`: Sec. 6 tables with differences to the original DA3, then each
  enhancement's own metrics, plus difference plots.
- Locally (no compute, just JSON), the same report is
  `python scripts/compare_results.py --out reports/comparison.md`.

## 6. What not to do

- ❌ **Don't change `MAX_SCENES` / `DATASETS` between the baseline run and the analysis** (or between
  06 sessions combined with `RESUME_FROM`). The analysis reads runs by tag, and the tags contain
  them. Records with different scene sets are never compared (by design).
- ❌ **Don't put the 06 probe, large-view or region-zoom numbers into Sec. 6 tables.** They come from
  new protocols (16 views per scene, 100–1000 views, oracle regions). Only the 06 Sec. 6 runs are
  comparable with the paper protocol, and only within their own group (same datasets).
- ❌ **Don't set `KEEP_EXPORTS = True` for all 06 Sec. 6 runs**: each run keeps ~2 GB in `/tmp`.
- ❌ **Don't change `configs/foveated_analysis.yaml` after seeing 06 results** (margins, primary
  configurations, selectors). A different plan needs a new version, the deviation logged in
  [FOVEATED_ANALYSIS_PLAN.md](FOVEATED_ANALYSIS_PLAN.md), and both analyses reported.
- ❌ **Don't report an INCONCLUSIVE gate as PASS or FAIL**, and don't drop the secondary,
  robustness or rescue rows from the write-up.
- ❌ **Don't compare Self-Audit pose rows with the 03_eval baseline rows of another commit or
  solver.** Compare inside one protocol group; the reference row is in the same table.
- ❌ **Don't read the depth-uncertainty numbers of 7Scenes like HiRoom's.** 7Scenes GT depth is
  Kinect depth, not registered to the RGB camera, so per-pixel errors include that offset. HiRoom
  (synthetic) is the clean case.
- ❌ **Don't tune anything on the test data.** The audit is fitted leave-one-dataset-out. With a
  single dataset it falls back to leave-one-scene-out, and the record says so.
- ❌ **Don't delete `eval_self_audit/` before the analysis has run.** It holds the dumps.
- ❌ **Don't put mixed-lens (10_lens) numbers next to plain Sec. 6 numbers.** The input differs (30% of the views
  zoomed); the records carry `protocol.input` so `da3.compare` keeps them apart. Compare arms within the protocol.
- ❌ **Don't change `configs/lens_analysis.yaml` after seeing 10_lens results.** Log any deviation in LENS.md §10.
