# Mira V2: six environments test (Dec 14, 2026)

**Status:** results for owner review. Nothing has been changed since this run.

**Rules kept:**
- No training and no new models. The existing V2 stack was downloaded again onto a fresh RTX 5060 Ti 16 GB box.
- 18 images (6 environments × 3 seeds), no reruns or cherry-picking.

## Workflow (exact settings: `config.json`; code: `envs.py`)

| Item | Setting |
|---|---|
| Recipe | **Identity recipe B + face pass** (`ai-influencer-studio/v3/v31_settings.json`), the best V2 identity recipe measured so far |
| Base model | Z-Image Turbo bf16, with the `qwen_3_4b` text encoder (lumina2) and the `ae` VAE |
| Body pass | `mira_v2` LoRA at 1.0 + Realstagram at 0.4. 8 steps, cfg 1.0, res_multistep/simple sampler, shift 3. |
| Face pass | Face crop resized to 1024 px, redrawn with `mira_v2` at 1.0 and denoise 0.5, then blended back with a feathered mask. Skipped when the face is already more than 35 % of the image width. |
| Sizes | Close-up and medium shots: 1024×1280. Full body: 896×1536. |
| Seeds | 9101–9153, with the face-pass seed = seed + 500 |
| Prompt | Identity anchors: shoulder-length straight black hair, dark brown eyes, soft round face, East Asian features, bangs, freckles. Body wording: the C18 dataset wording, *"normal healthy curvy build, clothing size medium"*. Then the shot, pose, outfit, place, light, and a phone-photo style. All 18 prompts are in `config.json`. |
| Time | About 34 s per image including the face pass, 18 s when the face pass is skipped. The whole run took 9.5 min. |

## Measured scores (`scores.csv`, raw and final; faces against the approved references)

| | SFace mean vs 5 primaries | SFace vs C14 | SFace vs C24 |
|---|---|---|---|
| Raw (median) | 0.523 | 0.481 | 0.601 |
| **Final, after face pass (median)** | **0.538** (range 0.47–0.62) | **0.520** | **0.634** |

- **Face pass:** it raised the medium and full-body shots, for example E1_cafe_3 vs C14 from 0.444 to 0.553 and E5_rooftop_3 from 0.444 to 0.535. It lowered E6_garden_3 from 0.612 to 0.541.
- **Eye-colour readings:** iris L is above 35 for E4_hotel_1, E5_rooftop_3, E6_garden_1 and E6_garden_2. By eye, the eyes are dark brown in all of them; the high readings come from catchlights, bright sun or a small face. These readings are questionable.

## By-eye review (`review.json`, each criterion scored 1–5)

| Image | Face | Body vs C18 | Background | Light / shadow | Anatomy | Quality | Verdict |
|---|---|---|---|---|---|---|---|
| E1_cafe_1 | 4 | – | 5 | 4 | 5 | 4 | **KEEP** |
| E1_cafe_2 | 5 | 4 | 5 | 4 | 5 | 5 | **KEEP** (best) |
| E1_cafe_3 | 4 | 2 | 4 | 4 | 4 | 4 | REJECT (body) |
| E2_nyc_1 | 4 | – | 5 | 4 | 5 | 4 | OK |
| E2_nyc_2 | 5 | 4 | 5 | 4 | 4 | 5 | **KEEP** |
| E2_nyc_3 | 4 | 3 | 5 | 4 | 4 | 4 | OK |
| E3_beach_1 | 4 | – | 4 | 3 | 5 | 4 | OK |
| E3_beach_2 | 4 | 2 | 5 | 4 | 4 | 4 | REJECT (neckline, body) |
| E3_beach_3 | 4 | 3 | 4 | 4 | 4 | 4 | OK |
| E4_hotel_1 | 5 | – | 4 | 4 | 5 | 3 | **KEEP** |
| E4_hotel_2 | 4 | 3 | 5 | 4 | 5 | 5 | **KEEP** |
| E4_hotel_3 | 3 | 3 | 4 | 4 | 4 | 4 | OK |
| E5_rooftop_1 | 4 | – | 5 | 3 | 4 | 4 | OK |
| E5_rooftop_2 | 5 | 3 | 4 | 3 | 4 | 4 | OK |
| E5_rooftop_3 | 4 | 2 | 4 | 3 | 4 | 4 | REJECT (body) |
| E6_garden_1 | 3 | – | 5 | 3 | 4 | 4 | REJECT (wink) |
| E6_garden_2 | 3 | 2 | 5 | 3 | 4 | 4 | REJECT (face, neckline) |
| E6_garden_3 | 4 | 2 | 4 | 3 | 3 | 4 | REJECT (top-down framing) |

**Result: 5 KEEP, 7 OK, 6 REJECT.** The reason for each image is in `review.json`.

## Findings

1. **Identity is the most consistent so far.**
   - All 18 images show the same girl, with the approved shoulder-length hair. None has the bob that appeared in the benchmark.
   - The face is often a little fuller than C14/C24, and the freckles are denser.
2. **The body overshoots C18 in full-body shots.**
   - The C18 wording gives a larger bust and a thicker waist than C18 in about 5 images.
   - The closest match is E4_hotel_3, followed by E2_nyc_3 and E3_beach_3.
3. **Necklines drift.** Sundress and satin prompts came out with deeper cleavage than asked for (E3_beach_2, E6_garden_2, E5_rooftop_1). Non-explicit, but not the intended look.
4. **The weakest area is how light falls on her.**
   - Sunset, candle light and hard midday sun mostly produce an evenly front-lit face, like a fill light or a flash.
   - The backgrounds themselves are realistic in all 6 environments.
5. **Full-body framing:**
   - 896×1536 gave proper head-to-feet framing in 4 of 6 environments.
   - E6_garden_3 came out from a high camera angle, which distorts the proportions.
   - Faces in full-body shots are 120–235 px wide.
6. **Anatomy:**
   - Hands are correct in every image with visible hands (cup, book, coffee).
   - Feet are correct.
   - Problems found: one unprompted wink, and flyaway hair lines that look like artifacts (E4_hotel_1, E3_beach_1).

## Files

**GitHub** (`identity/envs_2026-12-14/`):
- `envs.py`, `config.json` (prompts, seeds, workflow), `scores.csv`, `review.json`, `ref_stats.json`
- `sheets/`: 3 environment sheets + face crops compared with C14/C24
- `faces/`: raw and final face crops
- `images/`: 1100 px previews, raw and final, for all 18

**HF** (`yuvraj1205/mira-flux-lora/identity/envs_2026-12-14/`):
- full-resolution PNGs (raw and final)
- the same metadata and sheets
