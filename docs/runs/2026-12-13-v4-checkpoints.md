# Mira v4 checkpoint sweep vs v2: 12-prompt benchmark (2026-12-13)

**Setup:** the same 12 prompts × seeds 7001–7003, in two groups:
- 8 prompts with the hair phrase;
- 4 of those with no hair words.

Recipe: LoRA 1.0 + Realstagram 0.4, 8 steps. **RAW** is the image as generated; **FIXED** adds the v2 face pass at 0.5.

**SFace:** similarity to the 40 v2 anchor photos; ≥ 0.45 counts as a match.

**Data on HF** (`bench/v4/`):
- per-model raw/fixed images, `results.json`, `summary_rep12.json`;
- `rep12_all.json`;
- side-by-side sheets `compare_v2_vs_v4_sXXXX_{raw,fixed}_N.jpg`;
- scripts.

**Order run (owner plan):**
1. 3500.
2. 2500: identity better than 3500.
3. 1500: run because 2500's identity improved.
4. 3000: run because 2500 was also better overall by eye.

## Scores

| Model | RAW mean (≥0.45) | FIXED mean (≥0.45) | RAW, hair phrase | RAW, no hair words | FIXED, no hair words |
|---|---|---|---|---|---|
| **v2** (baseline) | **0.432** (33%) | **0.448** (47%) | 0.433 | **0.429** | 0.442 |
| v4 step 1500 | 0.355 (6%) | 0.403 (23%) | 0.350 | 0.363 | 0.392 |
| v4 step 2500 | **0.401** (14%) | 0.417 (31%) | 0.417 | 0.369 | 0.391 |
| v4 step 3000 | 0.385 (11%) | 0.401 (20%) | 0.406 | 0.344 | 0.362 |
| v4 step 3500 | 0.382 (9%) | 0.408 (20%) | 0.399 | 0.351 | 0.402 |

**Acceptance rule:** RAW ≥ v2 − 0.01 = 0.422 and better angle/expression hits. **All 4 checkpoints FAIL** on identity. The best is step 2500, 0.021 short.

## By eye (side-by-side sheets)

- **Angles and expressions are learned early and hold at every checkpoint:**
  - true side profiles (u03: 2 of 3 from step 1500 on, where v2 gave 0 of 3);
  - a three-quarter low angle (cat_low; strongest at 3500, moderate at 2500);
  - a clearer angry scowl (cat_angry);
  - comparable sad, surprised, back view and high angle;
  - photorealism comparable to v2.
- **Identity:**
  - faces vary more between seeds than v2 at every step;
  - step 1500 looks the least like Mira;
  - step 2500 is the closest.
- **Without hair words:**
  - hair length and face drift at every step (e.g. u01_nohair seed 7002 is a different-looking woman with brown hair);
  - v2 stays consistent without hair words.
- **Anatomy:** no hand failures at sheet resolution. There are angle-related proportion oddities (wide stance on a low-angle shot, a large head on a high-angle shot).

## Diagnosis

1. **Not simple under- or over-training.**
   - Identity rises from 1500 to 2500, then falls slightly to 3000/3500, but never reaches v2 at any step.
   - Angle and expression control are already present at 1500.
   - Extending training is therefore not supported by the evidence.
2. **Dataset-related identity drift is the most likely cause.**
   - 44 of the 84 training images are studio sets (v3, Bank12, gap); this is the dataset's makeup, not part of the measurement.
   - Those sets have a slightly different face, hazel eyes and a bob, and they carry every angle and expression the LoRA learned.
   - The LoRA blends the two faces.
3. **Hair captioning made identity depend on the prompt.**
   - With hair words, identity is better (0.399–0.417 at steps 2500–3500).
   - Without hair words, identity is worst (0.344–0.369), while v2 holds at 0.429.

## Status

**GPU experimentation is stopped (owner rule: all three fail).** Every checkpoint, the optimizer state, the training log and config, and all benchmark data are preserved on HF.

v2 remains the production LoRA.

The options below are evidence-based. None is being run without the owner's decision.

- **(a) Use v4 step 2500 only where v2 fails** (side profiles, low angles, strong anger), with the v2 face pass. v4 2500 FIXED scores 0.417; v2 RAW scores 0.432.
- **(b) Data-side fix** (the evidence points here; not started, it would need retraining):
  - weight or limit the studio images whose face differs from v2;
  - stop captioning hair, or caption it only where it differs from the trigger default.
