# Reference Bank Validation Test (12 images) - lean plan

**Goal:** the 12-image validation test from `docs/superpowers/specs/2026-12-12-reference-bank-design.md`: high-quality,
consistent, photorealistic Mira images. Owner direction (Dec 12): no over-engineering; reuse official workflows and
existing code; identity = existing face gate + owner's eye; verify compatibility before renting.

## Compatibility check (done Dec 12, no GPU)
Official templates saved unmodified in `bank/workflows/` (from github.com/Comfy-Org/workflow_templates):
| Template | Nodes | Models | Settings |
|---|---|---|---|
| `template_qwen_multiangle.app.json` (3D camera) | all ComfyUI core (`CameraAngle` is core: comfy_extras/nodes_camera_angle.py) | qwen_image_edit_2511 (int8_convrot; bf16 also accepted), Lightning-4steps 1.0, multiple-angles LoRA 1.0, qwen_2.5_vl_7b_fp8_scaled, qwen_image_vae | 4 steps, cfg 1, shift 3.1, CFGNorm, reference latent method index_timestep_zero |
| `templates-1_click_multiple_character_angles-v1.0.json` | core only | same, bf16 | 8 fixed views from one photo (45/90 deg left/right, low angle, aerial, close-up, wide) |
| `image_qwen_image_edit_2511.json` (edits / emotions) | core only | qwen_image_edit_2511 (fp8mixed; bf16 accepted), Lightning-4steps, same TE + VAE | 4 steps, cfg 1 |
- Every model file is already installed by `ai-influencer-studio/v5/setup_v5.sh` (bf16 diffusion model, Lightning LoRA,
  multiple-angles LoRA, fp8_scaled text encoder, VAE). **No new downloads, no custom nodes.** Only need: ComfyUI updated
  to the current release (core `CameraAngle` node).
- Licences: Qwen-Image-Edit-2511, Lightning and Multiple-Angles LoRAs Apache-2.0; Z-Image Turbo to confirm on its model
  card during setup (5 min, before generating).
- Important difference found: the official graph uses shift 3.1 + CFGNorm + `index_timestep_zero` reference latents;
  my Dec 11 custom wiring had none of these. That may explain the face drift we saw (11/25), so the official template
  is a fair new test, not a repeat.

## Tasks
1. **`bank/bank12.py` (one small script, reusing studio code):** masters with the existing v2 recipe (`mira3.wf_photo`
   + v2 LoRA 1.0, 8 steps, cfg 1, white background prompt); angles and emotions by loading the saved templates
   (converted to API format by ComfyUI itself at run time) and changing only image, camera angle / prompt and seed;
   2 fixed seeds per shot; `qc.check` + `qc.safety` on each; one review sheet; `run.json` (prompts, seeds, model files,
   scores, ComfyUI version). Images + sheet + run.json -> private HF `bank/mira/validation/`; script + run.json -> GitHub.
2. **GPU session (owner rents; cap 2.5 h / $2 all-in, owner watches the clock):** `setup_v5.sh` + ComfyUI update ->
   one throwaway run per template -> 12 shots x 2 seeds -> sheet -> owner reviews; pass/fail by the design's rule;
   fallback ladder from the design only. No full bank, no LoRA training.
