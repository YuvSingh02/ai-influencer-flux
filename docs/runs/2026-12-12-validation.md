# Validation run 2026-12-12 (12 shots x 2 seeds) - result: FAILS the face rule as written

Host: Vast RTX 6000 Ada 48 GB, ComfyUI 0.43.0, PyTorch 2.10 cu130. Run 17:49-18:17 UTC. Images, sheet and full
`run.json` (prompts, seeds, models, scores): private HF `yuvraj1205/mira-flux-lora/bank/mira/validation/`.
Models: z_image_turbo_bf16 + mira_v2 1.0 + REALSTAGRAM_ZIMG 0.4 (masters); qwen_image_edit_2511_bf16,
qwen_2.5_vl_7b_fp8_scaled, qwen_image_vae, Lightning-4steps, multiple-angles LoRA (official template graphs).
Licences confirmed on model cards: all Apache-2.0.

| # | Shot | Face (seed a / b) | Body ratios |
|---|---|---|---|
| 1 | standing front (master) | 0.501 / 0.495 pass | "fail" (reference unreliable, see below) |
| 2 | sitting front (master) | 0.498 / 0.534 pass | "fail" (same) |
| 3 | close-up (master) | 0.516 / 0.483 pass | - |
| 4 | three-quarter 45 | 0.232 / 0.329 | within 10% |
| 5 | side 90 | 0.230 / 0.232 (not face-checked) | within 10% |
| 6 | back 180 | no face (not face-checked) | within 10% |
| 7 | low -30 | 0.280 / 0.315 | owner's eye |
| 8 | high +60 | 0.203 / 0.156 | owner's eye |
| 9 | happy | 0.388 / 0.391 | - |
| 10 | angry | 0.338 / 0.259 | - |
| 11 | sad | 0.399 / 0.445 | - |
| 12 | surprised | 0.405 / 0.438 | - |
Face rule: 3/10 (need >= 8/10) -> FAIL.

Notes
- Body check reference was built from only 5 of the 40 approved photos (the rest are not full-body), and even the v2
  masters (#1, #2) fail it -> the body score is not trustworthy; body judged by eye.
- By eye (Claude): angles really rotate (3/4, side, back, low, high) and the body and outfit stay consistent with the
  master; emotions are strong and readable with the same hair/bangs; faces in angry/sad look slightly narrower;
  #7 seed 1071 shows a studio light stand in the background.
- The face checker (SFace) scores small full-body faces and strong expressions low even for the same person; the
  rule may be measuring the checker's limit as much as drift. Owner decides.
Spend: instance 17:20-~18:25 UTC, about 1.1 h, under $1 all-in.
