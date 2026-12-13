# Qira Valen: 5-post / 20-image production test (2026-12-13)

**Setup:**
- **Model:** v4 checkpoint 2500 at 1.0, Realstagram 0.4, Z-Image Turbo, 8 steps, cfg 1, 1024×1280 (4:5), trigger `zmira`.
- **Not used:** the v2 LoRA and the v2 face correction.
- **Product shot:** P2_02 uses no character LoRA.

**Character reference:** `qira_reference_ref_9006.png`, chosen from 6 candidates (`reference_candidates.jpg`).
- **Fixed descriptor in every character prompt:** "with a chin-length black bob with blunt bangs and light freckles".

**Prompts:** each one is `zmira, <JSON image prompt>, <descriptor>. <JSON common_prompt>`, with the seed 9100 + post×10 + index. Logged in `qira_log.json`.

**RAW vs REFINED:**
- **RAW:** the generation, preserved unchanged.
- **REFINED:** a v4-LoRA face pass (`mira3.face_detail` with v4 step 2500, denoise 0.5).

**Not supported:**
- **Reference-image conditioning:** the pipeline has none for Z-Image (no IP-Adapter/PuLID installed; no downloads allowed). The carousel "use the cover as reference" rule could therefore not be applied as conditioning. Consistency comes from the descriptor and outfit text, and is measured against the reference.
- **The JSON negative prompt:** at cfg 1, Z-Image Turbo ignores it.

## Facial consistency vs the Qira reference

SFace cosine; OpenCV's same-person threshold is 0.363. 19 character images, all with a detectable face.

| | Mean | Min | Share ≥ 0.363 |
|---|---|---|---|
| RAW | 0.467 | 0.308 | 89.5% (17/19) |
| REFINED | 0.477 | 0.347 | 89.5% (17/19) |

| Post | RAW | REFINED |
|---|---|---|
| 1 Off-Duty Model | 0.397 | 0.414 |
| 2 What's in My Bag | 0.523 | 0.528 |
| 3 Pilates and Matcha | 0.466 | 0.471 |
| 4 Weekend in Malibu | 0.503 | 0.500 |
| 5 One Dress, Three Ways | 0.461 | 0.485 |

## By eye (`contact_all20_raw.jpg`, carousel sheets)

**Duplicate person: 4 of 20 images are unusable.** P1_01, P3_03, P5_03 and P5_04 each show two copies of the same woman.
- **Likely cause:** the common-prompt phrase "Same woman as the character reference". With no reference conditioning, the model reads it as two women.
- Not re-run (owner rule: no extra experiments).

**Outfit continuity breaks:**
- P1_04 lost the blazer and jeans.
- P3_02 is not on a reformer.
- P3_01 has no ponytail; the descriptor forces the bob.

**What works:**
- The P2 sweater and brown bag, P4 linen shirt and trousers, and P5 black dress hold across their carousels.
- The P2_02 product flat lay is clean.
- The natural phone-photo look is achieved in most frames.

**No NudeNet flags.**

**Hands:** mostly plausible at sheet size. P2_04, the lip-gloss close-up, should get a full-resolution check.

**Usable as-is:** 13 of 20. After removing the 4 duplicate-person images and 3 continuity misses, these remain: P1_02, P1_03, P2_01, P2_02, P2_03, P2_04, P3_04, P4_01, P4_02, P4_03, P4_04, P5_01, P5_02.

## Files

- **Here (previews, JPEG q90):** `raw/`, `refined/`, the carousel sheets, the contact sheets, the logs and the scripts.
- **Full-resolution PNGs:** HF `yuvraj1205/mira-flux-lora:production/qira_test_2026-12-13/`, and the owner's local `Downloads/content creation/Qira Valen test 2026-12-13/`.
