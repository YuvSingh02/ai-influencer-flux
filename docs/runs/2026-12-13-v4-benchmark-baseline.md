# v4 benchmark: v2 baseline (2026-12-13)

**Setup:** `bench_v4.py`. 24 fixed prompts × seeds 7001–7003 = 72 images. Recipe: LoRA 1.0 + Realstagram 0.4, 8 steps.

**Scoring:**
- **RAW:** the image as generated, with no face fix.
- **FIXED:** the same image after the v2 face pass at 0.5.

**Data on HF:** `yuvraj1205/mira-flux-lora:bench/v4/v2/` (raw/, fixed/, results.json, summary.json, sheets).

## Identity (SFace vs the 40 v2 anchors)

| Set | Raw mean | Raw ≥0.45 | Fixed mean | Fixed ≥0.45 |
|---|---|---|---|---|
| All 72 (69 faces) | 0.437 | 36% | 0.473 | 59% |
| 10 val captions (30) | 0.440 | 43% | n/a | n/a |
| 12 unseen prompts (36) | 0.433 | 27% | n/a | n/a |
| low/angry prompts (6) | 0.444 | 50% | n/a | n/a |

1 image was flagged unsafe by NudeNet. The face pass adds +0.036 to the mean, which is why v4 is judged on RAW first.

## By eye, from contact sheets (approximate, thumbnail level)

| Category (prompts) | v2 hits |
|---|---|
| Three-quarter (u01, u12, val_three_quarter) | ~8/9 |
| Back / back three-quarter (u02, u09, val_back) | ~6/9 (val_back came out facing the camera) |
| Side profile (u03, u11, val_side) | ~1/9 (mostly turned to the camera) |
| Low angle (cat_low, u04) | 0/6 |
| High angle (u05, u10, val_high) | ~1/9 |
| Happy / laughing (u01, val_happy) | 6/6 |
| Surprised (u08, val_surprised) | ~4/6 |
| Sad (u07, val_sad) | ~2/6 |
| Angry (cat_angry, u06) | ~1/6 (arms crossed, but a mild expression) |

**Main v2 weaknesses:** side profiles, low and high angles, angry and sad.

v4 checkpoints get the same scoring. The final comparison uses side-by-side sheets of each prompt (v2 vs v4) at higher resolution.
