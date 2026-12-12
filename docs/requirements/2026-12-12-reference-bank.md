# Requirements: Mira reference bank (owner, 2026-12-12)

Status: requirements only (owner's words, lightly organised). The design comes after the owner confirms these.

## Why
The ultimate goal is a reusable AI filmmaking pipeline that works for Mira and for future characters.
The first step is a clean reference bank, not finished Instagram photos.

## What a reference bank is
A reusable collection of 30-50 approved, high-quality images of Mira that any model can take as references
(scene generation, image-to-video, a better LoRA later if needed) without retraining.
Reference bank is not LoRA training.

## Must have
- Mira's original v2 face and body, with exactly the same face and body proportions in every image.
- Camera angles: front, side, back, top (high) and low angle.
- Emotions: happy, angry, sad, surprised (strong, clearly readable).
- Poses: standing, sitting, walking.
- Plain white or neutral backgrounds.

## Rules
- Official, proven workflows with their published settings. No custom wiring, no experimenting.
- Each pipeline is independent: models do not need to share the same LoRA; pipelines pass images to each other.
- Before renting a GPU: verify model compatibility, licensing, VRAM requirements and workflow dependencies;
  define acceptance criteria and estimated cost.
- No new LoRA training unless it is shown to be necessary.

## Later (after the bank is approved, not in scope now)
Realistic scene generation, image-to-video, voice cloning, lip sync.
