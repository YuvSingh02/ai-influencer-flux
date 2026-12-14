# Mira full-body generation plan, V2 (Dec 14, 2026)

**Status:** PLAN ONLY. No images generated, no GPU rented, no models downloaded. Waiting for owner approval.

## The shot

- Mira stands naturally with her arms relaxed.
- Her whole body is visible, head to feet.
- Fitted clothing that does not reveal much.
- Plain neutral studio background.
- Camera at eye level, with no wide-angle distortion.
- **Face** matches C14 and C24.
- **Upper body** matches C18:
  - shoulders ≈ 2.6 face widths;
  - waist ≈ 0.61 of the shoulder width;
  - waist ≈ 0.69 of the hip width.
- Natural skin and realistic anatomy.

## 1. Review of the existing V2 workflows

| Workflow (source) | Settings | Result for this kind of shot |
|---|---|---|
| **v2 dataset recipe** (`ai-influencer-studio/v2/mira2.py`) | Z-Image Turbo + **v1** LoRA 0.9 + Realstagram 0.6, 1024×1280, 8 steps, cfg 1. Phone-photo prompt. Body words: *"normal healthy curvy build, clothing size medium"*. | Produced all 40 V2 photos, including C18 (body) and C11 (full length). It used the v1 LoRA and real-life backgrounds, so it does not give Mira V2's face directly. |
| **v2 content recipe** (`mira2.py photo`) | Z-Image + **mira_v2** 0.9 + Realstagram 0.6. Body: *"toned slim-waisted figure"*. | Made to slim her down to about 25 % body fat, so the body is **slimmer than C18**. Wrong for this goal. |
| **Identity recipe B** (`v3/v31_settings.json`, A_base) | Z-Image + **mira_v2 1.0 + Realstagram 0.4**, 8 steps, cfg 1, res_multistep/simple, shift 3. Then the **face pass**: face crop at 1024 px, mira_v2 1.0, denoise 0.5, feathered blend. | **Best measured identity:** mean SFace 0.472 against approved V2, versus 0.420–0.432 for the other recipes. This is the core to reuse. |
| **v4 studio** (`v4/mira4.py studio`) | Recipe B base at 832×1344, white seamless e-commerce prompt, *"average slim build"*, then FASHN try-on and refine. | Built for client garments. FASHN is not needed here. The slim body words are wrong for C18. |
| **Bank12 master #1** (`ai-influencer-flux/bank/bank12.py`) | **Exactly this shot**: recipe B, 896×1344, *"full-length photo facing the camera, standing straight, arms relaxed, her whole body visible from head to feet"*, white t-shirt + jeans + sneakers, white seamless studio, **no body words**, face pass 0.5. | **Already tried. Failed identity by eye** (audit #128, SFace 0.491). It shows Western-looking features, lighter hazel eyes and a short bob, and the body is slimmer than C18. |

**Conclusion:** the best existing workflow is **identity recipe B with the face pass**. It has not been tested for this shot with the right prompt. Used as Bank12 used it, it drifted. The likely causes, all from evidence in this repo:

1. **The studio prompt is outside the LoRA's training domain.** All 40 training photos are phone snapshots in real places. The words *"seamless white studio, e-commerce"* weaken the learned face (the same pattern was seen in the V4 studio set).
2. **The face is small.** At 896×1344 a head-to-feet face is about 60–80 px wide. The face pass then has to redraw it about 12× larger, so the prompt and the model's general priors carry the result, not her identity.
3. **No identity anchors in the prompt.** *"blunt bangs + freckles"* with no ethnicity, eye colour or hair length drifts to a generic freckled girl with a bob.
4. **No body words, and Realstagram adds no body.** The output came out slimmer than C18. The dataset wording *"normal healthy curvy build, clothing size medium"* is what produced C18.

## 2. Proposed workflow: recipe B, adjusted (exact files in this folder)

`workflow_api.json` (ComfyUI API format) and `prompts.txt`.

**Stage 1: generate**

| Setting | Value |
|---|---|
| Base model | `z_image_turbo_bf16.safetensors` |
| Text encoder | `qwen_3_4b.safetensors` (lumina2) |
| VAE | `ae.safetensors` |
| LoRAs | `mira_v2.safetensors` 1.0, then `REALSTAGRAM_ZIMG.safetensors` 0.4 |
| Sampling | ModelSamplingAuraFlow shift 3.0; KSampler 8 steps, cfg 1.0, `res_multistep`, `simple` |
| Negative | ConditioningZeroOut (negative prompts are useless at cfg 1) |
| Size | **896×1536** (was 896×1344), so the face is bigger: about 90–110 px instead of 60–80 |
| Seeds | 7101–7106 |

**Stage 2: face pass** (existing `face_detail`, unchanged)

1. Find the face with YuNet.
2. Crop it with a 0.9× margin and resize the crop to 1024 px wide.
3. Run img2img with `mira_v2` 1.0 (no Realstagram) at **denoise 0.5**, using the same prompt plus *"detailed face, sharp eyes, realistic skin texture"*.
4. Blend it back with a feathered mask covering 18 % of the crop.

**Stage 3: no further refine.** Each extra pass risks changing the body.

### Prompts: two variants, tested side by side

Both share the same identity, body and clothing text.

- **Identity:** `zmira`, mid-20s, **East Asian features, soft round face, dark brown eyes, shoulder-length straight black hair**, signature blunt straight bangs and freckles. These anchors come from C14 and C24.
- **Body:** *"a normal healthy curvy build, clothing size medium"*, the dataset wording that produced C18.
- **Pose:** stands naturally facing the camera, weight on both feet, arms relaxed by her sides, hands open, **whole body visible from the top of her head to her shoes**, a slight soft smile.
- **Clothes:** a fitted plain black crew-neck t-shirt tucked into high-waisted straight-leg blue jeans, with white sneakers. Fitted but not revealing. The black top over blue jeans makes the shoulders, waist and hips easy to measure.
- **Variant A, studio wording:** plain light grey seamless studio backdrop, soft even diffused light, camera at her eye level from about 4 m with an 85 mm lens, no lens distortion.
- **Variant B, phone wording (closer to the LoRA's training):** taken by a friend about 4 m away holding the phone at her eye level, 2× telephoto, plain empty light grey painted wall, soft window daylight, candid iPhone photo.

The full prompt text is in `prompts.txt`. Grey is chosen over pure white so the skin and face exposure stay natural.

**On "eye-level, no wide-angle distortion":**
- A 4 m distance with an 85 mm or 2× telephoto description keeps the head-to-body ratio true, unlike our close selfies.
- At 4 m, an eye-level camera makes her legs look about 3–5 % shorter. A camera at waist height would avoid that, but it is not what you asked for. A waist-height variant can be added if you want it.

## 3. Pilot: one controlled run, then stop and report

- **12 takes:** 2 variants × 6 seeds. Each take has a raw image and a face-passed image, and both are kept.
- **Face gate** (all must pass):
  - SFace against C14 ≥ 0.47 **and** against C24 ≥ 0.47. For reference, real Mira scores 0.55–0.69 against these two.
  - Mean against the 5 approved primaries ≥ 0.50.
  - Iris colour: L ≤ 20 and ΔE ≤ 10 against the primaries' median.
  - **Final check by eye** against C14 and C24, because SFace over-scored the V4 drift.
- **Body gate:** 5 % grid overlay, landmarks placed by eye. Same method as the body report.

  | Measure | Target | C18 value |
  |---|---|---|
  | Shoulder ÷ face width | 2.4–2.95 | 2.63 |
  | Waist ÷ shoulder | 0.56–0.68 | 0.61 |
  | Waist ÷ hip | 0.64–0.75 | 0.69 |
  | Head-to-body | ≈ 7–7.5 heads | – |

  Also checked: feet and shoes fully in frame.
- **Anatomy and realism:**
  - 5 fingers on each hand;
  - no merged or extra limbs;
  - natural feet and shoes;
  - no waxy skin (cheek-texture metric within the reference range);
  - one person only;
  - NudeNet safety pass (the existing gate).
- **Report:**
  - contact sheets (raw vs face pass);
  - per-take scores and reasons;
  - which variant wins;
  - accepted count.

  Results go to GitHub (sheets and JSON) and HF (full resolution).
- **No retries or extra seeds beyond the 12 without approval.**

**If the pilot fails identity:** I stop and report. Possible next steps, each needing approval:

1. Raise the face-pass denoise to 0.6 or add a second pass. Cheap, but it may smooth the skin.
2. Generate at 1024×1792. Bigger face, but Z-Image is less tested at that size.
3. **Qwen-Image-Edit 2511** with C14 and C24 as face inputs and C18 as the body input. It needs about 40 GB of extra downloads, and earlier Qwen edits drifted the face (STATUS.md, K_rot). Not recommended as the first step.

## 4. GPU, downloads, time, cost

**Models.** All are the project's existing, already-used models, downloaded again onto the box by `setup_v2.sh`. None of them is new.

| File | Size |
|---|---|
| `z_image_turbo_bf16.safetensors` | ~12.3 GB |
| `qwen_3_4b.safetensors` | ~8 GB |
| `ae.safetensors` | ~0.3 GB |
| `REALSTAGRAM_ZIMG.safetensors` | small |
| `mira_v2.safetensors` (private HF) | small |
| YuNet + SFace ONNX | already on the current box |

Total about 21 GB, roughly 5–10 min to download. The video and ControlNet models in `setup_v2.sh` would be skipped.

**GPU:**
- **24 GB recommended** (RTX 3090, 3090 Ti, 4090 or A5000). This is what every past V2 run used; the hybrid run was on a 3090 Ti.
- **The current box is an RTX 3060 12 GB.** Z-Image bf16 plus the 4B text encoder do not fit at once. ComfyUI would offload to system RAM (the box has 31 GB), which should work but about 2–4× slower. This is an estimate, not tested.
- Disk: about 40 GB free needed. The current box has 52 GB.

**Time estimate** (scaled from measured runs: about 10 s per 1024×1280 photo on an A6000, and 441 GPU-seconds for the 39-image hybrid run on a 3090 Ti):

| | 24 GB GPU | Current 3060 12 GB |
|---|---|---|
| One take (generate + face pass) | ~25–35 s | ~1–2 min |
| 12-take pilot + gates | ~10 min | ~20–30 min |
| Setup (downloads) | ~10 min | ~10 min |
| **Total box time** | **~25–35 min** | **~35–45 min** |

**Cost.** I have not checked live prices, so these are assumptions; check the actual price on Vast.

| Box | Assumed price | Pilot cost |
|---|---|---|
| 24 GB on Vast | ~$0.20–0.40/h (the hybrid run assumed $0.25/h) | **≈ $0.10–0.25** |
| Current 3060 (already running) | its listed hourly rate | ~45 min |

## 5. Approval needed

1. Proceed with the pilot as above: 12 takes, 2 variants, then stop.
2. Which GPU: keep the current RTX 3060 12 GB (slower, no new rental), or rent a 24 GB box (faster).
3. Download the existing V2 models (about 21 GB) onto that box.
