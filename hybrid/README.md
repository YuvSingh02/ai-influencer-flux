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

---

# Results: one controlled run (2026-12-13, RTX 3090 Ti 24 GB)

**Settings:** V4 step 2500 at 1.0 + Realstagram 0.4, 8 steps, cfg 1, 1024×1280. V2 is used only for refinement.

**Files:**
- **Here:** previews in `results/`.
- **Full resolution:** HF `yuvraj1205/mira-flux-lora:hybrid/mira_v2v4_2026-12-13/`.
- **Decision logs:** `results/gate1.json` (gate and route per image, with reasons), `results/final.json` (re-gate after refinement), `results/report.json`, `results/log.json` (SFace vs the v2 anchors and timings).

**Phase 3 sweep (`results/sweep_sheet.jpg`):** V2 img2img at 0.35, 0.50, 0.65 and 0.80 on TQ03, AN03 and SP03.
- The face barely changed at any strength (SFace +0.03 at most).
- The best was 0.65 (TQ03 0.366, AN03 0.372, SP03 0.288).
- **V2 img2img cannot pull a V4 face back to Mira while keeping the composition.**

| | Count |
|---|---|
| Raw V4 accepted unchanged | **3 / 18** (LA03, HA01, SU03) |
| Recovered by V2 face pass | 2 / 9 tried (SP01, LA01) |
| Recovered by V2 img2img (0.65) | 0 / 2 tried |
| Recovered by V4 regen (2 seeds max) | 3 / 4 tried (TQ02, HA02, HA03) |
| **Final accepted** | **8 / 18 (44%)** |

**Per category:**

| Category | Accepted |
|---|---|
| High angle | 3/3 |
| Low angle | 2/3 |
| Side profile | 1/3 |
| Three-quarter | 1/3 |
| Surprised | 1/3 |
| Angry | 0/3 |

**Failure reasons (`final.json`):**
- **Face pass skipped:** it does nothing when the face is wider than 35% of the frame (TQ01, LA02, SU01). This is a hard limit of the existing face pass.
- **Face pass not enough:** it raised SFace but the face still is not Mira (SP02, SP03, SU02), or it lowered identity (AN02).
- **img2img did not change the face** (TQ03, AN03).
- **AN01:** regen fixed the expression, but the face is still not Mira.

**Cost:**
- 441 GPU-seconds for the whole run: 18 generations, 12 sweep images, 9 face passes, 2 img2img passes, 8 regens.
- At an assumed $0.25/h: about $0.004 per accepted image.

**Comparison** (rep12 benchmark, same scoring style):
- **Standalone V2:** keeps identity (raw SFace 0.432) but misses angles (side profile about 1/9, low 0/6, high about 1/9) and angry (about 1/6).
- **Standalone V4 step 2500:** hits angles but identity is low (raw SFace 0.401, 14% ≥ 0.45).
- **Hybrid:** 44% fully accepted, with Mira identity and the requested angle or expression. It works for high and low angles. It does not work for angry, and only partly for close-up identity.

**Conclusion:**
- The routing logic works, and V4 regen is the most useful recovery step.
- V2 refinement only helps when the face is small or medium.
- Close-up identity recovery would need a face pass that also handles large faces (this pipeline skips them), and a test of that. Not done (owner rule: stop after the controlled experiment).
