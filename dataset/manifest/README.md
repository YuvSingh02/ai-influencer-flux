# Mira dataset v4: FINAL (2026-12-13)

**Status: final, pending the owner's go-ahead to train.** All images are AI-generated; Mira is a synthetic character.

**The training folder holds train-split images only.** Rejected and held images are physically absent from the folder and from HF: the HF train/val folders are mirrored with deletion.

## Files

- **Manifest:** `manifest.json` / `manifest.csv`, one row per image: split, group_id, val_category, hair, caption, source, HF paths, resolution, seed, settings, note.
- **Previews:** `previews/<id>.jpg` with the matching `.txt` caption.
- **Rejection log:** `rejected.json`.
- **Review sheets:** `inspect/` (face, eye and hand pages), `hair/` (hair-length sheets), `neardup.json`.
- **Source of every decision:** `build_manifest.py` / `manifest_src.json`.
- **Full-resolution files on HF:** `yuvraj1205/mira-flux-lora:dataset/mira_v4_2026-12-13/{train,val}/` (PNG + .txt).

## Split: 84 train + 10 val (94 images), 57 groups, no group in both splits (script-checked)

**Lineage:** every generated image is traced to its root guide, including removed or unpicked intermediates (e.g. G23 → L03, P3 → L02).

**Root guides inside the Bank12 session:** Bank12 images, including the pose references 07 and 08, form a single family. That family is all in train (17 images):
A02_2304, A03_2301, A06_2304, A07_2305, C_bank12_pass__bank12_01_s1010, C_bank12_pass__bank12_02_s1021, C_bank12_pass__bank12_03_s1030, C_bank12_pass__bank12_06_s1060, D_bank12_eye__bank12_05_s1051, D_bank12_eye__bank12_09_s1091, D_bank12_eye__bank12_11_s1111, D_bank12_eye__bank12_12_s1121, G23_2204, G26_2202, L03_2401, P3_low_2104, P4_high_2101.

**Other groups:**
- the same v2 outfit session;
- the v3 studio session;
- G09 → B02, G05 → B04 and A08 → H04;
- the d070/d024 near-duplicate pair.

**Validation:** one independent single-image group per category.

| Category | Image |
|---|---|
| close-up | A_core_v2__v2_025 |
| side | A_core_v2__v2_062 |
| front | G01_2204 |
| three-quarter | G03_2201 |
| back | G10_2204 |
| surprised | G17_2204 |
| sad | E05_2301 |
| happy | E09_2304 |
| full body | P05_2301 |
| high | H02_2406 |

**Low angle and angry have no validation image.** Every low-angle image belongs to the Bank12 family, and E02 (the only angry image) moved to train. Both categories are benchmarked with prompts instead (`cat_low` and `cat_angry` in `train/bench_v4.py`).

## Coverage

**Train**

| Dimension | Counts |
|---|---|
| Shot size | waist-up photo 38, full-body photo 22, close-up photo 13, thigh-up photo 11 |
| Orientation | facing the camera 60, three-quarter view 13, back three-quarter view 4, side profile 4, back view 3 |
| Camera | eye-level 72, high angle 5, slightly high angle 4, low angle 3 |
| Expression | neutral 37, smile 31, sad 5, laugh 4, not visible 3, surprised 3, angry 1 |
| Hair | a chin-length bob 52, shoulder-length straight hair 22, long straight hair past her shoulders 10 |
| Background | studio 45, lifestyle 39 |

**Val**

| Dimension | Counts |
|---|---|
| Shot size | full-body photo 7, close-up photo 2, waist-up photo 1 |
| Orientation | facing the camera 6, three-quarter view 2, side profile 1, back three-quarter view 1 |
| Camera | eye-level 9, high angle 1 |
| Expression | neutral 4, smile 2, annoyed 1, surprised 1, sad 1, laugh 1 |
| Hair | a chin-length bob 8, shoulder-length straight hair 1, long straight hair past her shoulders 1 |
| Background | studio 8, lifestyle 2 |

## Captions

**Exact format, with the actual hair length added before "wearing":**

`zmira, [shot], [orientation], [head direction], [camera height], [expression], [pose], with [hair], wearing [clothing], [background], [lighting].`

**Hair length was checked image by image** on the `hair/` sheets, using three classes: a chin-length bob, shoulder-length straight hair, and long straight hair past her shoulders.

## Removed (rejected.json, 17 images)

| Reason | Images |
|---|---|
| Owner, round 1 | P01, E10, E03, P5 |
| Owner, round 2 | E01, E04, T02 |
| Inspection | G07 and S02 (eye colour), G08 ("ZMIR" text on the shoe) |
| Near-duplicates | G14, G15, P1, A04, G04, B03, bank12_04 |

## Known limits

- **Angry:** 1 training image (E02).
- **Low angle:** 2 training images (G23, L03).
- **Three-quarter low/high:** none (owner's option 2).
- **P6 is barefoot.**
- **Borderline hazel eyes remain** in some studio images.
