# Slide guide: enhancement #5, ZoomNest (Canva slides 18–23)

Replaces the draft text now on slides 18–23 of the Canva deck "DA3 Overview and Enhancement". Every number comes from
[docs/ZOOMNEST.md](../docs/ZOOMNEST.md) §14, the Z1 records in
[figures/zoomnest/z1_da3-small/](figures/zoomnest/z1_da3-small/) and [docs/LENS.md](../docs/LENS.md) §12 (plan v2 / v3).

**The story in one sentence:** #4 showed that a second DA3 pass on zoomed views halves their fine-structure error, and
that tokens alone produce that gain, not the extra pixels. ZoomNest bet that spending more tokens where the photographer
zoomed would add detail. It failed its pre-registered best-case gate, because a second pass over a normal full frame
adds nothing. The #4 gain only appears against a token-starved view.

**Setting tags:** every number is **[official]** (released DA3-Small weights, network unchanged) on our **+zoom
benchmark** (the paper's frames plus exact virtual telephotos; HiRoom 2×, ETH3D 2× / 5×).

## Style (copy slides 1–16)

- White slide. Keep the template title (black, bold) with the short red underline, and the logo top left.
- Content goes in **rounded pastel panels with a 2–3 px coloured border**. Each panel heading is bold, coloured, with
  ①②③ (as on "Formulation" and "New Visual Geometry Benchmark"). The body text is centred and black, with key words in
  bold.
- Panel colours (as in the deck): blue `#d4eef8` / border `#6cc3e2` / heading `#1f7fc4`; green `#d3efdf` / `#62bf8d` /
  `#2e9e5b`; peach `#fde2c6` / `#f3a65f` / `#e8792a`; pink `#fbd3dc` / `#ee8197` / `#c8102e`; lilac `#e7daf3` /
  `#b48fd8`.
- End each slide with one bold **"⇒ …" takeaway line** and a small icon, as on slides 4–5.
- Figures: `reports/figures/zoomnest/slides/*.png` (white background, Arial, the deck's colours). In Canva: Uploads →
  upload the PNGs → drag them onto the slide. Rebuild them with `python scripts/zoomnest_slide_figures.py`.
- Remove the draft text boxes ("Slide 1: …", "Message: …", "Visual: …") from each slide. If you want them, put them in
  the presenter notes.

## What the draft got wrong

| Slide | Draft says | Problem | Use instead |
|---|---|---|---|
| 18 | "DA3 throws away the zoomed detail" / "Zoomed photos hold detail DA3 never sees" / visual: 504 px vs full-resolution crop | Tells a story about **pixels**. #4's v3 control had already shown, before #5, that the extra pixels add nothing (−0.4% of the gain); #5 bet on **tokens** (H_tok), and its own diagnostic confirms it (1.005) | "Where the idea came from: detail follows tokens"; figure `s1` |
| 18 | "−52% (37/37 scenes)", without saying against what | The −52% is on the 30 HiRoom scenes; 37 = HiRoom + 7Scenes. Above all, it was measured **against padded, token-starved views** | "−52% on HiRoom 2×, lower in every scene"; the padded baseline is explained on slide 23 |
| 18 | "Approach:" | This slide is the motivation, not the approach | — |
| 19 | Level 2 = "the zoomed region"; "a lesson from #4" | Level 2 is a pass over **every photo that sees the region** (≤ 16 virtual zoom views). Nesting falls back to per-view fits. The angular-resolution rule (F1) comes from #2 and #4 | See slide 19 |
| 20 | "HiRoom and ETH3D, 2x and 5x" | HiRoom is 2× only (its photos are 1024 px). The zoomed photos are **virtual telephotos**, not phone photos | See slide 20 |
| 22 | "the premise fails, not the code" | "Not the code" cannot be shown. What *is* shown: even a perfect merge would land near 1.0 | See slide 22 |
| 22 | "DA3 does not perceive zoom: it reads the focal length at 0.78x" | 0.78× is **HiRoom only** (ETH3D 0.995, pooled 0.82). All level-2 views share one focal length, so this is a short focal estimate, not #4's zoom-perception failure | See slide 22 |
| 22 | "DA3-Small at 504 px already resolves all the detail it can" | Overclaim: we tested one method at 2× / 5× | "A second pass on a full frame adds nothing (1.005)" |
| 23 | "Finding: detail follows tokens, not pixels" | Only half true after #5. Pixels never helped, but more tokens helped **only a token-starved view**; on a full frame they added nothing | The throughline on slide 23 |
| 23 | "stopped the project after about 1.5 h of GPU time" | **False.** 1.54 h was only the sixth, deciding Kaggle session. Z1 took six sessions (two of 11–12 h) because of evaluation fixes 6–10 | "Decided 3 days after the freeze, before Z2–Z5, Base, Large and the demo" |
| 23 | "Next: … a head with an RGB skip path" | Not planned, and it needs training (outside training-free). At most an open idea | Next = demo 3c |
| 23 | "3DGS and MVS … no clear gain" | True, but that photo set could not show a gain (1× photos taken close, 3DGS too coarse, 2 test views). DA3's own cloud met the rule only at its threshold | Add the limit (slide 23) |

---

## Slide 18: Where the idea came from: detail follows tokens

**Layout:** three panels in a row (blue / green / peach) at the top; figure `s1_tokens_not_pixels.png` below them,
centred, about 60% of the slide width; takeaway line at the bottom.

**① Fixed budget** (blue)
> DA3 resizes every photo to **504 px**: the same number of tokens per photo. A 12 MP photo keeps 1/64 of its pixels.
> A detail you zoomed on gets **no extra tokens**.

**② The clue from #4** (green)
> A **second DA3 pass** on the zoomed views, nested into the first, cut their fine-structure error by **52%**
> (HiRoom 2×, lower in every scene).

**③ The control** (peach)
> The same tokens with blurred pixels gave the **same gain**. The real extra pixels explain **−0.4% [−1.4%, +0.4%]**
> of it: the gain is **token count**.

**⇒** *If DA3 spends more tokens where the photographer zoomed, does the detail get finer?*

**Say:** the figure's numbers are per-view means from #4's control run. One caveat we only understood later: in #4 the
zoomed view sat on a padded (black) canvas, with a quarter of the patches. Slide 23 comes back to it.

## Slide 19: ZoomNest: spend extra tokens where the photographer zoomed

**Layout:** figure `s2_pipeline.png` across the full width (it already has the five numbered panels and the Z0 line).
Below it, three small panels with ✓ headings, as on "Minimal Prediction Targets":

- **✓ Region from rays** (green): the zoomed photo's **viewing rays** through the level-1 geometry, not its own depth.
  #4 showed that DA3 places a zoomed photo as if the camera had moved closer.
- **✓ One angular resolution** (blue): every level-2 view is at the zoomed photo's angular resolution, because DA3's
  depth scale follows its patch grid (#2, #4).
- **✓ Training-free** (lilac): released weights, network unchanged. Level 2 covers **every photo that sees the region**
  (≤ 16 views), rendered from the full-resolution originals. (The no-op, Z0 PASS, is already the line under the figure.)

**⇒** *The bet (H_tok): more tokens on a region give finer depth there.*

**Say:** with no zoomed photo, the output is bit-identical to the released DA3 (Z0 PASS, Small and Base). If the block
fit fails, the region is nested view by view. The other two
hypotheses (H_eq, H_int) can be mentioned verbally; the gates never reached them.

## Slide 20: The test: give the method its best case first

**Layout:** figure `s3_gate_ladder.png` across the top; two panels below; takeaway line.

**① Z1, the headroom gate** (pink)
> ZoomNest with **ground-truth cameras** against the released DA3, on the zoomed regions. **PASS** only if the whole
> 95% CI of the error ratio is **≤ 0.90**. **FAIL stops #5.**

**② Data and metric** (blue)
> **+zoom benchmark:** the paper's frames plus **exact virtual telephotos**, rendered from the full-resolution
> originals. HiRoom 30 scenes (2×), ETH3D 11 scenes (2× and 5×).
> **Fine-structure error:** log-depth gradients at full GT resolution, the metric of #4's −52%.
> DA3-Small [official]; scene bootstrap, 4,000 resamples.

**⇒** *GT cameras remove camera error: if even this cannot cut the error by 10%, the real method cannot.*

**Say:** the rules and the config were frozen on 2026-11-30, before any ZoomNest code or run (SHA-256 stored).

## Slide 21: Result: even with perfect cameras, it gets worse

**Layout:** headline number large at the top left; figure `s4_z1_result.png` on the right two thirds; a small panel of
facts on the left.

**Headline (large):** **1.181 [1.107, 1.272]**, against a pass rule of ≤ 0.90 → **Z1 FAIL**

**Facts panel** (pink)
> Worse in **28 of 30** HiRoom scenes
> Region AbsRel **0.044 → 0.083**
> Cost: **2.7×** the tokens, **2.5×** the time
> **Not run** (pre-registered stop): Z2–Z5, ablations, DA3-Base / Large, the real-photo demo

**⇒** *A clear fail, not a borderline one: the whole CI lies above "no change".*

**Say:** the ETH3D rows are point estimates (hollow points). Their CIs are not in our committed records, so the figure
draws none.

## Slide 22: Why it failed: no new detail, and the merge adds error

**Layout:** figure `s5_diagnostic.png` across the full width; three panels below; a small grey line "post-hoc
diagnostic" under the title.

**Under the title (small, grey):** *Post-hoc diagnostic, defined after seeing HiRoom; descriptive, no gate.*

**① No detail of its own** (blue)
> Each level-2 view on its own pixels against level 1 along the same rays: **1.005 [0.958, 1.063]**. It is better in
> only 391 of 1,258 views. **Even a perfect merge would land near 1.0.**

**② The merge adds error** (peach)
> Replaced frames: **1.250 [1.139, 1.391]**. **60%** of the extra error comes from where the two levels meet (6% of
> the pixel pairs), 27% from inside the level-2 views, and 13% from seams (0.1% of the pairs).

**③ Exact cameras do not rescue it** (pink)
> Through the true cameras: **1.667 [1.120, 2.944]** (ETH3D 1.65 → 1.34, HiRoom 1.20 → 1.71). DA3's level-2 depth
> goes with its own cameras, which read the focal length short on HiRoom (0.78×; ETH3D ≈ 1.0).

**⇒** *The premise H_tok fails: on a full frame, the second pass has no extra detail to give.*

## Slide 23: Conclusions

**Layout:** the throughline in large type at the top; figure `s6_when_tokens_help.png` below it (about 55% of the
width, left); two columns of panels on the right, as on the deck's "Conclusions" slide (green = claim, pink = do not
claim); takeaway line at the bottom.

**Throughline (large):** *Extra pixels never added detail to DA3-Small; extra tokens helped only a token-starved view.*

**What we claim** (green panels)
- **Pre-registered negative result:** ZoomNest fails its best-case gate (DA3-Small, HiRoom 2×, ETH3D 2× / 5×).
- **Not a camera problem:** the gate already had GT cameras.
- **#4's −52% explained:** it was measured against a padded view with a quarter of the patches. Against a full frame,
  a second pass adds nothing (1.005).
- **Consistent with the architecture:** the Dual-DPT head reads only token features, with no RGB skip path. This is a
  plausible reason, not a tested one.

**What we do not claim** (pink panels)
- **That zoomed photos never help:** we tested DA3-Small with virtual telephotos only. Base, Large and real photos were
  not run.
- **Outside DA3:** our real-photo demos (3DGS, MVS; one fountain, 2 test views) showed no clear gain either. But that
  photo set could not show one: its 1× photos were taken close, and 3DGS was too coarse.

**⇒** *Next: demo 3c, a new capture (far photos, 2× / 5× from the same spot, close-range reference), rules written
first.*

**Say (optional):** the gate settled #5 three days after the freeze, before the costly part (Z2–Z5, Base, Large and the
demo) was run. Do not quote a GPU-hour figure: the deciding session took 1.5 h, but Z1 needed six Kaggle sessions
because of evaluation fixes. In demo 3b, DA3's own cloud met its rule only at the threshold (6 / 8, a tiny effect, most
likely from more views). Mention it only if asked.

## Other slides to update

- **Slide 2 (Overview):** "Our Proposal" items → Where the idea came from · ZoomNest · The test · Result · Why it
  failed. Set the Conclusions page number to 23.
- **Slide 24 (References):** add GaussianLens (arXiv 2509.25603), the closest prior work: high-resolution views
  densify a user-chosen region, through a learned network. Also add arXiv 2611.17903 ("zoom = moving closer",
  monocular), which #4 cites.
