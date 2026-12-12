# Gap pilot (2026-12-13): 6 hard shots x 4 seeds, v2 LoRA only
Recipe: Z-Image Turbo + mira_v2 1.0 + realism 0.4, 8 steps, cfg 1, v2 face pass 0.5. Side/back/low/high used the
Bank12 image as a layout guide (img2img, denoise 0.80); angry and walking prompt-only. Seeds 2101-2104.
Full-resolution images, prompts, seeds, scores: private HF `yuvraj1205/mira-flux-lora/dataset/gap_pilot_2026-12-13/`.

| Shot | Angle/expression achieved | Face (SFace) | Problem |
|---|---|---|---|
| Side (guide 05) | yes, true profile | 0.19-0.28 (checker can't read profiles) | outfit copied from guide (white tee) |
| Back (guide 06) | yes | no face | outfit and pose copied -> near-duplicate of Bank12 06 |
| Low (guide 07) | yes, strong low angle | 0.41-0.48 | outfit copied from guide |
| High (guide 08) | yes | 0.38-0.43 | outfit copied; seed 2104 barefoot |
| Angry (prompt) | yes, strong and readable | 0.35-0.43 | none seen; outfit correct |
| Walking 3/4 (prompt) | yes, natural stride | 0.47-0.51 pass | barefoot in all 4 seeds |
