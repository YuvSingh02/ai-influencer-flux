# Design: Mira reference bank (Approach A), validation test first

Date: 2026-12-12. Status: APPROVED by owner 2026-12-12 with four corrections (applied: sections 6, 8, 9; reproducibility added in 10a). Requirements: `docs/requirements/2026-12-12-reference-bank.md`.

## 1. Intent
Build a clean, reusable reference bank of Mira: 30-50 approved images on plain backgrounds, covering angles, poses,
emotions and shot sizes, with exactly her v2 face and body. Any later tool (scenes, image-to-video, lip sync, a future
LoRA) takes these images as references without retraining. The same workflow must work for future characters.

**This document covers the 12-image validation test in full and the full bank only in outline.** The full bank runs
only after the owner approves the validation results.

## 2. Goals, non-goals, anti-goals
Goals
- Mira's original v2 face and body proportions in every image.
- Angles: front, three-quarter, side, back, high (top), low. Poses: standing, sitting, walking.
- Emotions: neutral, happy, angry, sad, surprised (strong, natural, readable). Shot sizes: close-up, medium, full body.
- Photorealistic skin texture, anatomically correct poses, plain white/neutral background.
- Reusable for future characters: nothing Mira-specific in the workflow code.

Non-goals (now): scenes/backgrounds, Instagram posts, video, voice, lip sync, new LoRA training.

Anti-goals (failure even if images are produced)
- A different-looking girl, or a slimmer/curvier body than v2.
- Custom-wired experiments, parameter tuning loops, or open-ended GPU sessions.
- Cut-and-paste compositing.

## 3. Constraints
- Official or widely used published workflows with their published settings. No custom wiring.
- Independent stages that pass images to each other; no model needs Mira's LoRA except Stage 1 (and the optional face fix).
- Hard cost caps (section 8). Stop at the cap whatever the state.
- Licences must allow commercial use (section 9).

## 4. Approaches considered (owner picked A)
| Approach | Trade-off | Decision |
|---|---|---|
| **A. Staged official templates**: v2 LoRA master -> official Qwen 2511 multi-angle template -> Qwen 2511 expression edit -> checks | Control per image; each stage swappable; side/back identity is the known risk | **Chosen** |
| B. KiraNugget Multiview Character Sheet (one workflow, all views + expressions) | Simple, but sheet layout, little independent validation, needs Civitai login | Fallback for a failing category |
| C. Everything from Z-Image prompts / ControlNet | Measured on Mira Dec 11: always front-facing; pose ControlNet ignored (pose match 0.07) | Rejected |

## 5. Stages (all settings are the published defaults)

### Stage 1 - Master images (identity, pose, shot size)
- Model: Z-Image Turbo bf16 + text encoder qwen_3_4b + ae VAE (ComfyUI official Z-Image Turbo workflow:
  https://docs.comfy.org/tutorials/image/z-image/z-image-turbo), 8 steps, cfg 1, with the Mira v2 LoRA at 1.0
  (HF `yuvraj1205/mira-lora`, trigger `zmira`). Already proven on Mira for the white-studio catalog (v4).
- Prompt: Mira's identity line + pose + shot size + "neutral expression, plain seamless white studio background,
  soft even light, photorealistic skin texture". Fixed seeds.
- Output: front-facing masters (standing full body, sitting full body, close-up; walking in the full bank).

### Stage 2 - Camera angles
- Official ComfyUI template "Generate Multiple Angles with 3D Camera Node":
  https://comfy.org/workflows/templates-qwen_multiangle.app-4724032fa666/
  (docs: https://docs.comfy.org/tutorials/image/qwen/qwen-image-edit-2511)
- Models (template defaults): qwen_image_edit_2511_bf16, Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16 (strength 1),
  qwen-image-edit-2511-multiple-angles-lora (strength 1, https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA),
  text encoder qwen_2.5_vl_7b, qwen_image_vae. Custom node: QwenMultiangleCameraNode
  (https://github.com/jtydhr88/ComfyUI-qwenmultiangle).
- Input: a Stage 1 master. Every angle is made from the master directly (never from another edited image).
- Angles: three-quarter (45 deg), side (90), back (180), low (front, -30 deg elevation), high/top (front, +60).

### Stage 3 - Emotions
- Official Qwen-Image-Edit-2511 edit workflow (template `image_qwen_image_edit_2511`,
  https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_qwen_image_edit_2511.json), default settings.
- Input: a Stage 1 master (close-up or medium). Prompt from a fixed list, e.g. "Change only her facial expression to
  angry: furrowed brows, tense mouth. Keep her face, hair, body, clothes and the white background exactly the same."
- One prompt per emotion (happy, angry, sad, surprised), written before the run.

### Stage 4 - Face fix (only when the fallback ladder calls for it)
- FaceDetailer from ComfyUI-Impact-Pack (https://github.com/ltdrdata/ComfyUI-Impact-Pack), default settings, with
  Z-Image Turbo + Mira v2 LoRA. One pass per image, never repeated.

### Stage 5 - Checks (automatic pre-filter, owner decides)
- Face identity: SFace cosine vs the 40 approved v2 photos, pass >= 0.45, front / three-quarter / low / high /
  emotion images only. SFace reads frontal faces; side and back views are judged by the owner only.
- Body proportions: body keypoints (rtmlib Wholebody/DWPose) on full-body images: shoulder width / hip width,
  leg length / torso length, shoulder width / height, compared with the median of the full-body v2 approved photos.
  Which ratios apply depends on the camera angle (table in section 6).
- Safety gate (NudeNet): clothed images only.
- Owner review of every image: same girl, same body, skin texture, anatomy (hands, limbs), expression readable.

## 6. Validation test (12 images) - the only run after approval
| # | Image | Made from |
|---|---|---|
| 1 | Standing, full body, front, neutral | Stage 1 |
| 2 | Sitting, full body, front, neutral | Stage 1 |
| 3 | Close-up, front, neutral | Stage 1 |
| 4 | Three-quarter (45 deg), full body | Stage 2 from #1 |
| 5 | Side (90 deg), full body | Stage 2 from #1 |
| 6 | Back (180 deg), full body | Stage 2 from #1 |
| 7 | Low angle (-30 deg), full body | Stage 2 from #1 |
| 8 | High / top angle (+60 deg), full body | Stage 2 from #1 |
| 9-12 | Happy, angry, sad, surprised, close-up | Stage 3 from #3 |

Each image: 2 fixed seeds, the better one is kept, both are shown on the review sheet.

**Pass rule (all three must hold):**
1. Face check: at least 8 of the 10 face-checkable images (#1, #2, #3, #4, #7, #8, #9, #10, #11, #12) score >= 0.45.
   (#5 side and #6 back are not face-checked: the checker reads frontal faces only; owner judges them.)
2. Body check: camera angle changes how ratios look, so each image is checked only on ratios its view can measure:
   | Image | Ratios checked (vs v2 reference median) | Tolerance |
   |---|---|---|
   | #1 standing front | shoulder/hip width, leg/torso length, shoulder width/height | +-10% |
   | #2 sitting front | shoulder/hip width only (legs bent) | +-10% |
   | #4 three-quarter | leg/torso length only (widths foreshortened) | +-10% |
   | #5 side | leg/torso length only | +-10% |
   | #6 back | shoulder/hip width only | +-10% |
   | #7 low, #8 high | none automatic (perspective distorts lengths); owner's eye; script flags anything beyond +-25% | - |
3. Owner approves the sheet: same girl, same body, realistic skin, correct anatomy, readable emotions.

If the test passes, the full bank runs in a later session under its own cap. If it fails, the fallback ladder
(section 7) applies within the same cap; anything not fixed by the ladder is reported, not tuned.

## 7. Fallback ladder (predefined; no other changes allowed)
Identity drift (face check fails or owner rejects the face)
1. Second fixed seed (already part of every image).
2. One Stage 4 face-fix pass.
3. If a whole category still fails (fewer than half of its images pass): that category is marked "not achievable with
   Approach A". In a later session, with owner approval, run option B (KiraNugget) for that category only.

Body proportion drift (ratios outside +-10% or owner rejects the body)
1. Second fixed seed.
2. Redo the angle from the master with the same shot size (full-body master for full-body views).
3. If still drifting: make that view directly in Stage 1 where the angle allows (three-quarter, slight low/high),
   otherwise mark the category and use option B as above.

Weak or distorted emotion
1. Second fixed seed. 2. The pre-written stronger prompt (one alternative per emotion, written before the run).
3. Mark the emotion; AdvancedLivePortrait Expression Editor (https://github.com/PowerHouseMan/ComfyUI-AdvancedLivePortrait,
   MediaPipe face detector for commercial use) is tested in a later session with owner approval.

## 8. Cost cap (all-in: GPU time + storage + bandwidth/downloads)
Vast.ai bills GPU time, disk storage and internet transfer separately; the caps below include all three.
Host selection rules: RTX 6000 Ada 48 GB, GPU <= $0.75/hour, storage <= $0.20/GB/month, download bandwidth
<= $5/TB, disk 150 GB, reliability >= 98%.
| Item | Estimate |
|---|---|
| GPU | ~$0.55-0.75/hour |
| Downloads (~60 GB of models per fresh instance) | <= $0.30 at <= $5/TB |
| Storage (150 GB, billed per hour while the instance exists) | ~$0.01-0.05/hour |
| Uploads to HF (results, small) | negligible |
| Session | Work | Time cap | All-in money cap |
|---|---|---|---|
| Validation (this design) | gates 0a-0c + downloads + 12 images x 2 seeds + checks + fallback ladder | **2.5 instance-hours** | **$2.00** |
| Full bank (after approval) | ~80 candidates -> 30-50 kept | 2.5 instance-hours | $2.00 |
| Whole reference bank project | | 5.0 instance-hours | **$4.00** |
Instance-hours count from the moment the instance is created until it is destroyed (storage is billed even when idle).
At the cap: stop, save everything to HF, report; the owner destroys the instance. Spend is logged per session
(start/stop times + host prices) in the run manifest.

## 9. Compatibility, VRAM, licences, dependencies (checked before renting)
| Part | Licence | VRAM / notes |
|---|---|---|
| Z-Image Turbo + Mira v2 LoRA | Apache-2.0 (confirm on model card at setup, gate 0) / ours | ~16 GB, proven on this GPU |
| Qwen-Image-Edit-2511 + Lightning + Multiple-Angles LoRAs | Apache-2.0 | 20B bf16, ran on 48 GB with ComfyUI offload (Dec 11) |
| qwen_2.5_vl_7b text encoder (template default, ~16 GB) | Apache-2.0 | new download; fp8_scaled already used by us |
| ComfyUI-qwenmultiangle node | check repo licence at gate 0 | new custom node |
| ComfyUI-Impact-Pack (FaceDetailer) | GPL-3.0 (tool use only) | already common; its face detector model is Ultralytics YOLO (AGPL, internal use) |
| rtmlib/DWPose, OpenCV SFace/YuNet, NudeNet | Apache / Apache / MIT | CPU or small GPU |
ComfyUI >= 0.41 (instance image had 0.43). Disk ~120 GB.

**Gates before generating (separate steps):**
- **Gate 0a - compatibility (no big downloads, ~10 min):** ComfyUI version >= 0.41; install the two custom nodes;
  ComfyUI starts and the template JSONs load with no missing nodes; HF access to every model repo confirmed;
  licences confirmed (Z-Image Turbo card, qwenmultiangle repo); free disk >= 120 GB. Any failure: stop and report.
- **Gate 0b - downloads (time-boxed 45 min, counts toward the cap):** only the files the templates name. If not
  finished in 45 min (slow host): stop, report; owner may pick a faster host.
- **Gate 0c - file check (~5 min):** every file present under the template's exact name, size and SHA256 recorded;
  one test generation per stage on a throwaway input to prove the graph runs.

## 10. Reusability for future characters
One `character.yaml` per character (LoRA file, trigger word, base model, identity prompt line, reference photos for the
checks). All stages read it; nothing Mira-specific in the code. Outputs go to HF under `bank/<character>/`.

## 10a. Reproducibility (owner requirement)
Saved for every run: the exact workflow JSONs (UI + API format), ComfyUI version and git commit, custom-node git
commits, every model file name + HF repo + revision + SHA256, prompts, seeds, sampler settings, scores (face, body,
safety), owner decisions, and spend log. Code, workflows and the manifest (no images) go to GitHub
`ai-influencer-flux` (public); images + manifest go to private HF `yuvraj1205/mira-flux-lora/bank/<character>/`.

## 11. Left to the builder
File layout and script names; converting the templates to API format without changing their settings; the review
sheet layout; saving results (images, scores, seeds) to HF `yuvraj1205/mira-flux-lora/bank/mira/validation/`.

## 12. Calls I made (owner can change)
- Every angle and emotion is made from a master, never from another edited image (limits identity drift).
- 2 seeds per image, better one kept (quality over quantity, small cost).
- Pass threshold 8 of 10 face-visible images (80%), matching the per-angle goal.
- Body tolerance +-10%.
- Side and back views judged only by the owner (the face checker cannot read profiles).
