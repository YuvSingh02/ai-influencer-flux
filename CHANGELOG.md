# Changelog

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
