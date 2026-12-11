# Changelog

## [0.2.0] - 2026-12-11
### Added
- Klein LoRA training (`train_klein.yaml`, ai-toolkit flux3, lr 4e-4, 3500 steps), checkpoint pick, side-by-side compare.
- Angle tests: Klein alone (front only), Qwen Multiple-Angles rotation, Klein route with face fix (12/26 + full-body),
  Z-Image route (5/26). Emotions test (22/22 face pass; reference background leak found).
- References cut out onto white (BiRefNet) - whole photos leaked background, framing and clothes.
- STATUS.md: next-session start guide; new direction = proven character-sheet workflow -> reference bank -> production.

## [0.1.0] - 2026-12-11
### Added
- `klein.py`: Mira on FLUX 3 Image Klein with her approved photos as reference images (no face adapter / InsightFace);
  20-shot benchmark (same shots, seeds and gates as the studio's `v5/bench.py`); angle x emotion dataset builder with
  face + safety gates, per-angle / per-emotion pass report and review sheets; `select` writes the training set + captions.
- `setup_klein.sh`: Klein distilled + base, Qwen3-VL text encoder, FLUX.2 VAE, ai-toolkit (own venv).
- `STATUS.md`: handoff file - what is measured, what is next, how to resume in a new chat.
### Changed (before first release)
- Dropped FLUX.1-dev + PuLID-Flux: FLUX.1-dev needs a paid licence; Klein is free under US$5M revenue and has
  reference images built in.
