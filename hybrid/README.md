# Mira V2/V4 hybrid pipeline: controlled experiment (plan)

**Goal:** use V4 step 2500 for the angles and expressions it handles (side profile, three-quarter, low and high camera, angry, surprised), and V2 to restore original Mira's identity, without losing the angle or expression.

**Inputs:**
- `experiment.json`: the owner's 18 prompts and seeds (3 per category).
- The existing LoRAs, read-only: `mira_v4_s2500`, `mira_v2`, Realstagram 0.4.
- Z-Image Turbo, 8 steps, cfg 1, 1024×1280.

The production scripts, the datasets and the LoRA weights stay untouched.

## Phases

1. **`gen`:** 18 raw V4 images, each timed.
2. **Gate (by eye, plus SFace vs the v2 anchors as a secondary signal):** checks identity, eye colour, facial geometry, body proportions, angle and pose, expression, anatomy and photorealism, and that only one person is in the image. The result is written to `routing.json`:
   - **accept:** every check passes. Keep the raw V4 image; it is not refined.
   - **facefix:** only facial identity fails. Apply the V2 face pass at 0.5.
   - **img2img:** face and body identity fail. Apply V2 img2img with the V4 image as the composition guide.
   - **regen:** angle, expression or anatomy fails. Generate again with V4 on 2 new seeds (bounded).
3. **`sweep`:** V2 img2img at denoise 0.35, 0.50, 0.65 and 0.80 on 2–3 rejected images. Pick the lowest strength that restores identity while keeping the angle, pose, expression, clothing and background.
   - `route <denoise>` then applies the routing.
   - Every refined image is gated again; any new defect means it is rejected. Results go to `final.json`.
4. **`report`:**
   - before/after contact sheets;
   - raw acceptance, face-pass recoveries, img2img recoveries and final acceptance;
   - per-category results and failure reasons;
   - GPU seconds and $ per accepted image (`GPU_USD_H` env var);
   - comparison against standalone V2 and V4, from the existing `bench/v4` rep12 results.

**Outputs:**
- **HF:** full resolution at `hybrid/mira_v2v4_<date>/`.
- **GitHub:** previews, sheets, the routing and final JSON, and `report.json`.

**Stop after one controlled run and report.**
