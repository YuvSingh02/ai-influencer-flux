# Mira dataset manifest — v1 (2026-12-12, after gap21)

**Not approved. No training.** All images are AI-generated (Mira is a synthetic character).

- `manifest.json` / `manifest.csv`: one row per selected image, with caption, source, HF original, resolution, seed and settings.
- `previews/<id>.jpg`: individual high-quality preview (1536 px long edge, JPEG q92). `previews/<id>.txt` holds the caption.
- Full-resolution originals are on private HF (`origin_hf` column):
  - v2 and v3 images: `yuvraj1205/mira-lora`
  - Bank12, pilot and gap21 images: `yuvraj1205/mira-flux-lora`
  - All 84 gap21 seeds plus `gap21.json` (exact prompts) are in `dataset/gap21_2026-12-13/`.
- `build_manifest.py` converts the eye-checked labels into the caption format.

## Counts

| | n |
|---|---|
| Owner-kept (v2 40, v3 8, Bank12 9) | 57 |
| Pilot keeps (P1, P3, P4, P6) | 4 |
| Pilot hold (P5 angry) | 1 |
| gap21 picks (1 seed per shot) | 19 |
| **Total** | **81** (target 84: 3 short) |

**gap21 rejects:**
- G11: near-duplicate of G04 (same guide, same outfit, same pose).
- G24: high-angle waist-up; head is bowed and the face is hidden.

## Coverage (81)

- **Shot size:** waist-up 36, full-body 22, close-up 14, thigh-up 9
- **Body orientation:** front 58, three-quarter 11, side profile 6, back three-quarter 4, back 2
- **Camera height:** eye-level 71, high 3 (+4 slightly high close-ups), low 3
- **Expression:** neutral 41, smile 28, laughing 4, surprised 3, sad 2, angry 1 (on hold), not visible 2
- **Background:** studio 40, lifestyle 41

## Known weaknesses (for the reviewer)

1. **Prompt-only generation often ignores the requested angle and returns a front view.**
   - G03 and G07 asked for a profile and came out three-quarter.
   - G06, G16 and G27 asked for three-quarter and came out front.
   - Captions describe what is actually visible; the `note` column records each mismatch.
2. **Emotions are thin.**
   - Sad: 2 images, and G16 is only slight.
   - Angry: 1 image, on hold.
   - G25 asked for sad and came out neutral.
3. **Bank12-guided images copy the guide's white tee and jeans** (G04, G14, G15, G23, P1, P3, P4).
   - G04 and G23 share a guide and an outfit, so they must stay in the same group.
4. **SFace scores are low on profiles, small faces and strong expressions.**
   - Identity was judged by eye.
   - The face_sface column holds only the audit scores of the 57 kept images.
5. **Captions for the 57 kept images were converted automatically from eye-checked labels.**
   - Background and lighting for lifestyle shots were inferred from the setting (e.g. "natural ambient lighting").
   - These are not individually verified; please flag any wrong ones.
6. **P6 is barefoot.**

## Next steps (pending approval)

- Fill 3 or more slots, preferably angry and sad, plus a true three-quarter low angle.
- Run DINOv2 ≥ 0.90 near-duplicate and session grouping.
- Take 12 validation groups (one per category), with no group split across train and val.
- Owner approval, then training.
