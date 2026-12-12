# Mira v4 LoRA: training plan (prepared, NOT started)

**Gate:** training starts only after ChatGPT's independent review of `dataset/manifest/` and the owner's approval.

## Config

**File:** `train_mira_v4.yaml`.

It is identical to the approved v2 run (`ai-influencer-studio/v2/train_photo_v2.yaml`) except for:

| Changed | v2 | v4 |
|---|---|---|
| Dataset | `dataset_v2` (40 lifestyle images, old captions) | `dataset_v4/train` (85 images, new caption schema) |
| Name / output folder | `mira_v2` / `train_v2` | `mira_v4` / `train_v4` |

**Unchanged:**
- **Model:** Z-Image Turbo with the ostris training adapter v2.
- **LoRA:** rank 32, alpha 32.
- **Optimiser:** adamw8bit, lr 1e-4, batch 1, bf16.
- **Schedule:** flowmatch with weighted timesteps; 3500 steps, saved every 250.
- **Data handling:** buckets 768/1024/1280, no flip, caption dropout 0.05.
- **Sample prompts:** the same as v2, so results compare like for like.

**v3.1 additions are deliberately left out:** DOP, EMA and 1024+-only buckets. v3.1 scored 0.457 against the 0.47 gate.

**Steps:** v2's best checkpoint was step 2500 out of 3500, which is about 62 passes over 40 images. 3500 steps over 85 images is about 41 passes. Every 250-step checkpoint is kept and the step is chosen by measurement. Extending the run beyond 3500 steps would be a separate decision.

## Checkpoint selection (after training)

**Prompts:** the 12 validation captions (`split == val` in the manifest), run on every checkpoint from 1500 to 3500 with 4 fixed seeds each. Inference uses the v2 recipe: Realstagram 0.4, 8 steps, cfg 1, face pass 0.5.

**Metrics:**
1. **Identity:** SFace mean against the 40 v2 anchors, with the ≥ 0.47 dataset gate, on face-visible views.
2. **Category hit-rate, judged by eye:** does the image show the requested angle, expression and framing?
3. **Anatomy and hands defect count.**
4. **The same 12 prompts on the current v2 LoRA, as the baseline.**

**Accept** only if v4 beats v2 on hit-rate and holds identity (SFace ≥ the v2 baseline − 0.01, and passes review by eye).

## Run (after approval)

1. Copy `dataset_v4/train` from HF (`dataset/mira_v4_2026-12-13/train`) to `/workspace/influencer/dataset_v4/train`.
2. Run `cd ai-toolkit && python run.py /workspace/influencer/train_mira_v4.yaml`.
