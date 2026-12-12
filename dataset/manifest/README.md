# Mira dataset manifest — v2 (after gap3)

**Not approved. No training until ChatGPT has reviewed the complete dataset.** All images are AI-generated (Mira is a synthetic character).

- `manifest.json` / `manifest.csv` hold one row per selected image: id, status, group, preview, caption (exact format), source, HF original, full resolution, seed, settings, SFace and note.
- `previews/<id>.jpg` is the per-image preview (1536 px long edge, JPEG q92). `previews/<id>.txt` holds its caption.
- `build_manifest.py` and `manifest_src.json` are the caption source. The instance renders previews from them.
- Full-resolution originals are on private HF, per the `origin_hf` column:
  - v2 and v3 images: `yuvraj1205/mira-lora`
  - Bank12, pilot, gap21 and gap3 images: `yuvraj1205/mira-flux-lora`
  - All seeds, prompts (`gap21.json`, `gap3.json`) and scripts: `dataset/gap21_2026-12-13/` and `dataset/gap3_2026-12-13/`

## Counts (102; 84 is no longer a hard limit)

| Source | n |
|---|---|
| Owner-kept: v2 40, v3 8, Bank12 9 | 57 |
| Pilot keeps (P1, P3, P4, P6) | 4 |
| Pilot hold (P5 angry) | 1 |
| gap21 picks | 19 |
| gap3 picks | 21 |

## Coverage

- **Shot size:** waist-up 40, full-body 35, close-up 17, thigh-up 10
- **Orientation:** front 73, three-quarter 14, side profile 8, back three-quarter 4, back 3
- **Camera height:** eye-level 91, high 4, slightly high 4 (close-ups), low 3
- **Expression:** neutral 48, smile 32, laughing 5, sad 5, surprised 5, angry 4 (1 on hold), not visible 3
- **Background:** studio 61, lifestyle 41

## gap3 (24 shots × 6 seeds = 144 images; all passed the NudeNet check)

**Picked:** 21 images, one per shot.

**Rejected shots:**
- **A01** (three-quarter, low angle, prompt-only): all 6 seeds came out front-facing at eye level. Prompt-only angle control failed again.
- **A05** (low-angle waist-up, guided): hips and torso are distorted, which breaks the no-exaggerated-proportions rule.
- **P02** (leaning on a wall): the lean pose was never achieved, and the best seed holds an object.

**Guide-strength test** (shots that use a Bank12 photo as a pose guide: seeds 2301–03 at denoise 0.80, seeds 2304–06 at 0.88):
- The camera angle held at both settings in all 5 guided shots.
- At 0.88 the leggings and trousers follow the prompt (A02, A04, A06), and in A06 the whole outfit follows it.
- The guide's white top still carries over in most shots, at both settings.
- No identity loss was visible at 0.88.
- **Conclusion: use 0.88 for guided shots from now on.**

**Mirroring a guide photo** (A02, A07) reliably gives the opposite profile or three-quarter view.

**Expressions:** the explicit prompt wording worked.
- Angry: E01, E02, E03.
- Sad: E04 (teary), E05 (looking down), E06 (hugging knees).
- Surprised: E07, E10.
- Laughing: E08.

## Known weaknesses (for the reviewer)

1. **The dataset is still mostly front-facing (73/102), with few low or high angles (3 and 4) and 3 back views.**
   - Prompt-only angle requests (three-quarter, low, high) mostly come out front-facing. Captions describe what is actually visible, and the `note` column records each mismatch.
2. **Guided images inherit the white top** (A02, A03, A04, A07, G04, G14, G15, G23, P1, P3, P4).
   - Group them per guide so the train/val split has no leakage.
3. **No three-quarter low-angle or three-quarter high-angle image exists yet.**
   - Prompt-only generation fails for these, and Bank12 has no guide photo for them.
4. **Captions for the 57 kept images were converted automatically from eye-checked labels.**
   - Background and lighting for the lifestyle shots were inferred from the setting.
5. **"Side profile" captions for gap3 don't say which way she faces.** I couldn't tell the direction reliably at preview size.
6. **SFace scores are low on profiles and strong expressions,** so identity was judged by eye.
7. **P6 is barefoot.**

## Next

1. **gap4:** three-quarter low and high angles, and more back views in varied outfits.
   - Method: use the accepted gap3 images (A06, A07, A04) as guide photos at denoise 0.88, which gives new outfits and the same angle.
   - Low and high camera angles are still needed. The next option is an official Z-Image ControlNet, after checking its licence.
2. Run DINOv2 ≥ 0.90 near-duplicate and session grouping, then select 12 validation groups.
3. ChatGPT reviews the complete dataset, then the owner approves, then training.
