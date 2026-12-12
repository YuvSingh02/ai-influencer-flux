# Mira dataset v4: final candidate for review (2026-12-13)

**Status: awaiting ChatGPT's independent review and owner approval. No training has started.** All images are AI-generated; Mira is a synthetic character.

**Generation is stopped after gap4, by owner decision.** No further models will be downloaded and no further Blender experiments will run.

## Files

- **`manifest.json` / `manifest.csv`:** one row per image. Columns: id, status, split, group_id, val_category, caption (exact format), source, HF original, resolution, seed, settings, note.
- **`previews/<id>.jpg` + `<id>.txt`:** a 1536 px preview and the caption of every image in the dataset.
- **`rejected.json`:** every image removed in this round, with the reason.
- **`inspect/p01–p27.jpg`:** inspection pages. Each image is shown full size, with a face/eye crop and both hand crops (RTMW whole-body keypoints).
- **`neardup.json`:** the layout and colour similarity screen.
- **`build_manifest.py` / `manifest_src.json`:** the source of every caption, rejection, group and split decision.
- **Full-resolution training set on HF:** `yuvraj1205/mira-flux-lora:dataset/mira_v4_2026-12-13/` with `train/` and `val/` (PNG + .txt captions), the manifest, inspection pages and scripts.
- **All generation seeds and prompts:** `dataset/gap21_2026-12-13`, `gap3_…` and `gap4_…`.

## Counts

**97 images: 85 train + 12 val.** 95 are kept; 2 are on hold (E01_2305 angry, E04_2303 sad), both in train.

**Removed this round (14):**

| Reason | Images |
|---|---|
| Owner rejects (4) | P01_2303, E10_2303, E03_2303, P5_angry_2102 |
| Inspection rejects (3) | G07_2201 (green-grey eyes); G08_2204 ("ZMIR" text on the shoe sole); S02_2403 (blue-grey eyes, and not a true profile) |
| Near-duplicates (7) | G14, G15, P1, A04, G04, B03, bank12_04 (each listed with its pair and score) |

**gap4:** 102 images generated, 9 selected. 2 of those were removed later: B03 as a near-duplicate, S02 for eye colour.

## Inspection method

**What I checked on every image:** the face and eye colour, both hands (via the crops), anatomy, body proportions and the framing against the caption.

**Caption fixes:**
- G01_2204: "neutral" → "annoyed expression".
- G21_2204: "side profile" → "three-quarter view".
- G25_2201: "neutral" → "slightly sad, looking down".
- E05_2301: "facing the camera" → "three-quarter view".
- P05_2301: "neutral" → "soft smile".
- A04_2305: "head-to-ankle" (owner fix; the image was later removed as a near-duplicate).

## Near-duplicates and grouping (no new model downloaded)

**DINOv2 isn't cached on this instance.** Using it would need a download, which goes against the no-new-downloads instruction. Instead, the screen uses a 48×72 grayscale layout cosine plus an HSV colour-histogram correlation (`neardup.py`).
- Every pair with layout similarity ≥ 0.85 was reviewed by eye. All 24 are listed in `neardup.json`.

**Groups (union-find) link:**
- v2 images with the same outfit (one session);
- the v3 studio session;
- the Bank12 session;
- guide lineage (an image generated from another dataset image used as a guide);
- remaining near-duplicate pairs.

This gives 63 groups. Each group sits entirely in train or entirely in val.

## Validation split: 12 categories, one independent group each, no leakage

| Category | Image | Category | Image |
|---|---|---|---|
| front | G01_2204 | close-up | v2_025 |
| three-quarter | G03_2201 | full body | P05_2301 |
| side | v2_062 | happy | E09_2304 |
| back | G10_2204 (back three-quarter) | angry | E02_2302 |
| low | P3_low_2104 | sad | E05_2301 |
| high | P4_high_2101 | surprised | G17_2204 |

Every validation image is a single-member group: no seed variant, guide descendant or near-duplicate of it is in train.

## Coverage

**Train (85):**

| Dimension | Counts |
|---|---|
| Shot size | waist-up 37, full-body 22, close-up 15, thigh-up 11 |
| Orientation | front 61, three-quarter 13, back three-quarter 4, side profile 4, back 3 |
| Camera height | eye-level 74, high 5, slightly high 4, low 2 |
| Expression | neutral 35, smile 32, sad 6, laughing 5, surprised 3, angry 1 (E01, on hold), not visible 3 |
| Background | studio 46, lifestyle 39 |

**Validation (12):** full-body 8, close-up 2, waist-up 2; studio 10, lifestyle 2.

## Open issues for the reviewer and owner

1. **Angry is the weakest category.**
   - Train holds only E01, which is on hold. E02 is held out for validation.
   - If E01 is rejected, training has no angry examples at all.
   - Option: move E02 into train and validate "angry" with prompts only.
2. **Hair length differs between sets.**
   - v2 lifestyle images have shoulder-length hair; the studio sets (v3, Bank12, gap) have a chin-length bob.
   - Captions don't describe hair, so the LoRA may learn both lengths.
   - Decide whether to caption hair length or accept both.
3. **Face and eye variation between v2 and the studio images.**
   - Studio images (Bank12, v3, gap) tend toward hazel eyes and a slightly different face shape from the v2 lifestyle photos, whose eyes are dark brown.
   - Clear outliers (green, grey or blue eyes) were removed. Borderline hazel remains, e.g. G03, T02, G27.
4. **Three-quarter low/high angles are still missing** (option 2 accepted). Low = 2 train images, high = 5.
5. **"Back" validation uses a back three-quarter view.** The 3 true back views are all in train.
6. **P6_walk_2104 is barefoot.**
