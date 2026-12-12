# Five production pipelines: status and plan (2026-12-13)

**Goal:** five pipelines, each one independently usable, commercially licensed, and reusable for future characters.

A new character should only need three things:
- a dataset built to the spec in `dataset/manifest/`;
- a character LoRA;
- a config entry (trigger word, identity anchors).

**Rule:** we do not repeat any approach that has already failed. Every pipeline ships with a measurable acceptance test.

| # | Pipeline | Proven | Failed (do not repeat) | Next method | Acceptance metric |
|---|---|---|---|---|---|
| 1 | Consistent character | Z-Image Turbo + `mira_v2` LoRA + Realstagram 0.4, 8 steps, face pass at 0.5. Gives SFace 0.45–0.60 vs the anchors. | Klein/Flux trial-and-error (Dec 11). The v3.1 dataset was lost along with the instance. | Train a new LoRA on the approved dataset (manifest v2+) with the new caption schema. | Fixed eval prompt set (12 val categories × 4 seeds): SFace mean ≥ v2 baseline, eye-review pass rate ≥ 90%, no anatomy defects. |
| 2 | Camera angle & pose | Bank12 photos used as guides for img2img at 0.80 hold the angle. | Qwen multi-angle edits drift identity (0.16–0.33). Prompt-only angles are unreliable: 5 of 19 gap21 shots came out frontal. | (a) Gap3 tests guide denoise 0.80 vs 0.88, and mirrored guides. (b) The new LoRA trained on angle-labelled captions, re-tested on prompt-only angles. (c) If (b) is not enough, an official Z-Image ControlNet (pose/depth). Its licence and existence must be verified before any download. | Angle hit-rate per category by eye, SFace on non-profile views. |
| 3 | Expressions | Prompt-only works for angry (P5), surprised (G17, G27) and laughing (G08, G20). | Qwen expression edits drift identity (0.26–0.45). | Prompt wording from the gap3 results, then the new LoRA with emotion-labelled captions. Sad is the weak spot: gap3 tests a stronger, more explicit prompt. | Expression hit-rate per emotion by eye, while identity holds. |
| 4 | Environments & lighting | v2 lifestyle images: scene and subject generated in one pass, with natural light. | Compositing a subject onto a background (risk flagged earlier). | Single-pass txt2img with the scene in the prompt. Relighting only via an official, licence-checked workflow, tested on a small A/B first. | Eye-review realism and lighting match, with identity holding across 10 scene types. |
| 5 | Image-to-video | Not started. | Not applicable yet. | After pipeline 1: evaluate one official I2V model (licence verified first). Animate approved stills. | Per-frame SFace drift ≤ 0.05 from the first frame, no limb or face artefacts, motion matches the prompt. |

**Order of work:**
1. Dataset (in progress).
2. ChatGPT review.
3. LoRA training (pipeline 1).
4. Re-measure pipelines 2 and 3 with the new LoRA.
5. Pipeline 4.
6. Pipeline 5.

Every run saves its workflow JSON, model versions, seeds and results to HF + git (see `docs/superpowers/specs/2026-12-12-reference-bank-design.md` §10a).
