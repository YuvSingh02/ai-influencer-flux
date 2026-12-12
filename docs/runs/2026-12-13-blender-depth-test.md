# Blender depth / mannequin test for three-quarter low and high angles (2026-12-13)

**Result: FAIL. Not scaled.** No dataset images came out of this test. Full-resolution results are on HF at `yuvraj1205/mira-flux-lora:bench/depth_2026-12-13/`.

## Before the test

- **Checked `ai-influencer-studio/v5/bench.py` and its changelog first.** On Dec 11, ControlNet Union 2.1 in *pose* mode was effectively ignored:
  - pose PCK was 0.07–0.08;
  - the face pass rate fell from 70% to 40% (strength 0.8) and to 30% (strength 1.0).
- **No new model was downloaded.** The test used `Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors`, which was already on disk.
  - Model card: depth is supported, the recommended `control_context_scale` is 0.65–1.0, and the licence is Apache-2.0.
- **The graph is the same as in bench.py** (`ModelPatchLoader` → `ZImageFunControlnet`), with a depth image in place of the skeleton.
- **The identity recipe was unchanged:** Z-Image Turbo + mira_v2 1.0 + Realstagram 0.4, 8 steps, face pass with v2 at denoise 0.5.
- **Depth maps:** `bank/depth/make_depth.py` (Blender 4.2.3 LTS, headless on the instance).
  - Scene: a neutral metaball mannequin (~1.65 m, standing) on a floor.
  - 4 cameras: three-quarter low and three-quarter high, each from the left and the right.
  - Encoding: near = white, far = black.
  - The same script also renders a shaded grey mannequin from the same cameras.

## Test A: ControlNet depth strength sweep (q_low_R and q_high_R, seed 2501, plus a no-ControlNet baseline)

| Strength | Result |
|---|---|
| 0.25, 0.40 | The depth map is ignored. Output matches the baseline: a front-facing view (eye-level for low, high angle for high). |
| 0.55 | The output collapses into the mannequin itself: flat shapes, depth-map tones, a dark background. One image was removed by the safety check. |
| 0.65 (recommended minimum, 2 seeds) | Same collapse. Stopped. |

There is a cliff between 0.40 and 0.55 with no usable setting in between. This matches the Dec 11 pose result: this ControlNet does not usefully steer Z-Image Turbo + the v2 LoRA in our pipeline.

## Test B: shaded mannequin render as the img2img guide (the proven Bank12-guide method)

2 cameras × denoise {0.85, 0.92} × 2 seeds; SFace 0.35–0.48.

- **Low:** the low floor line is kept, but she faces the camera. The three-quarter turn is lost.
- **High:** a clean high angle, but front-facing. The three-quarter turn is lost.
- **Likely cause:** a symmetric, faceless mannequin gives the model no direction cue. It reverts to a front view, the same failure as prompt-only generation.

## Conclusion

- Neither Blender route gives three-quarter low or three-quarter high views.
- No dataset images were taken from these tests. They are kept on HF as evidence only.
- Both routes are recorded as failed approaches and will not be repeated as-is.

**Options (owner decision needed):**
1. **A proper human base mesh with clear facial and body direction** (e.g. a CC0 MakeHuman/MPFB mesh) in the same Blender pipeline.
   - This is an asset download, not a model.
   - It tests whether a stronger direction cue fixes Test B. It probably does not fix the ControlNet cliff in Test A.
2. **Accept few three-quarter low/high images now,** caption angles honestly, and re-test angle prompting after the LoRA is trained on the angle-labelled dataset.
