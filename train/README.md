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

## Checkpoint benchmark: `bench_v4.py` (on HF at `bench/v4/bench_v4.py`)

**Fixed for every model:** the same prompts and seeds (7001–7003) and the same recipe: LoRA at 1.0 + Realstagram 0.4, 8 steps, cfg 1.

**24 prompts:**
- The 10 held-out validation captions.
- 2 prompt-only categories that have no independent validation image: `cat_low` (three-quarter low angle) and `cat_angry`.
- 12 unseen prompts with outfits, backgrounds, angles and emotions that are not in the dataset: red knit sweater in a park, denim jacket on a sidewalk, side profile at a cafe, trench coat on a rooftop at a low angle, summer dress on steps at a high angle, angry in an office, teary sad by a window, surprised at a station, back view in a gym, high angle in a kitchen, side-profile walk at night, three-quarter close-up at a beach sunset.

**Each image is scored twice:**
- **RAW:** no face fix. This is the LoRA's own result.
- **FIXED:** the same image after the v2 face pass at 0.5, so the face fix cannot hide a weakness.

**Metrics:**
- SFace mean and the share ≥ 0.45 against the 40 v2 anchors (raw and fixed), plus face-detection rate and NudeNet safety.
- A by-eye hit-rate for angle, expression and framing, plus hand and anatomy defects, judged from the raw and fixed contact sheets.

**Models:** v2 (the baseline, run first) and v4 at steps 1500, 2000, 2500, 3000 and 3500.

**Acceptance:**
- v4 beats v2 on the by-eye hit-rate;
- v4's raw SFace is at least v2's raw SFace − 0.01;
- no new anatomy or safety failures.

**Results:** `bench/v4/<model>/` on HF (images, results.json, summary.json, sheets). The summary table goes in `docs/runs/`.

## Prerequisites (approval needed: these are downloads, the same artefacts the approved v2 run used)

The instance has ComfyUI weights only. It does **not** have:
- ai-toolkit (code, `git clone ostris/ai-toolkit`);
- the diffusers-format base `Tongyi-MAI/Z-Image-Turbo`;
- the ostris adapter `zimage_turbo_training_adapter_v2`.

The v2 config needs all three. No new model types are involved.

## Run (after approval)

1. Copy `dataset_v4/train` from HF (`dataset/mira_v4_2026-12-13/train`) to `/workspace/influencer/dataset_v4/train`.
2. Run `cd ai-toolkit && python run.py /workspace/influencer/train_mira_v4.yaml`.
