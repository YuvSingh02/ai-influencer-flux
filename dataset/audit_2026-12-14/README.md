# Mira training data audit: V1, V2 and V4 (Dec 14, 2026)

**Status: CANDIDATE, NOT FINAL.** The owner must approve every image before anything is marked final or used for training.

## Result

| | V1 | V2 | V4 train + val | Total |
|---|---|---|---|---|
| Images audited | 37 | 40 | 94 | 171 |
| **CANDIDATE** | 0 | **40** | 0 | **40** |
| REVIEW (owner decides) | 30 | 0 | 1 | 31 |
| DUPLICATE | 0 | 0 | 40 (exact copies of V2) | 40 |
| REJECT | 7 | 0 | 53 | 60 |

- **Only the 40 approved V2 photos pass every check.**
- **V4 contains all 40 V2 photos byte for byte.** These are 38 in train and 2 in val. Only 54 V4 images are new.
- **All new V4 images fail identity and eye colour by eye.** They show Western features, lighter hazel or grey-green eyes, heavier brows and a short blunt bob.
  - Iris lightness is about 27 against 14 for V2, and the eye colour gap is about 15 against 5. Median iris lightness is 27.5 for V4 against 14.4 for V2.
  - SFace scored many of them at 0.45–0.53. On Dec 11 it was already shown to over-score look-alikes, so the eye check decides.
  - This matches the failed V4 LoRA benchmark.
- **V1 is a different design.** The face is narrower and longer, the build is slimmer with a smaller bust, the hair is long, and some images have a nose ring.
  - 30 high-quality V1 images are in REVIEW, because they cover angles and expressions that V2 lacks.
  - Mixing them in would pull the model toward the V1 look. This is the owner's call.
  - 7 V1 images are rejected for low identity or a different face.

## Files

| File | What |
|---|---|
| `METHODOLOGY.md` | Method and criteria: the measurements, thresholds, duplicate rule and the five by-eye checks |
| `audit.csv` | Every image: all scores, tier, reasons, and `copy_of` for duplicates |
| `scores.csv`, `dups.json`, `anchors_eye.json`, `sources.json` | Raw measurements, duplicate pairs, the V2 eye-colour reference, and the HF source of each image |
| `sheets/full_01-19.jpg` | Numbered contact sheets of all 171 images. The `#n` on a sheet is `n` in `audit.csv`. |
| `sheets/faces_01-06.jpg` | Numbered face crops with SFace, yaw and eye ΔE |
| `sheets/candidates_01-02.jpg` | The 40 candidates, C01–C40 |
| `sheets/review_01-02.jpg` | The 31 REVIEW images |
| `manifest.csv` / `manifest.json` | Candidate manifest: source repo, path, revision, sha256, caption, scores, notes, and an empty `owner_decision` |
| `COVERAGE.md` | What the candidates cover, and the missing angles, poses and expressions |
| `audit2.py`, `decide.py`, `publish.py` | Code to reproduce the audit |

## Full-resolution copies

The full-resolution candidates are in HF `yuvraj1205/mira-flux-lora`, folder `dataset/candidates_audit_2026-12-14/`. It holds:
- `images/`, byte-identical to the sources (sha256 checked);
- the manifest;
- the sheets.

The original datasets (`v2/dataset_v2`, `dataset/`, `mira_v4_2026-12-13`) were not changed.

## Constraints kept

- No images were generated.
- No training was run.
- No new models were added. The face tools are the project's existing YuNet and SFace gate files, downloaded again onto a fresh instance.
- No existing dataset was edited.

## Owner to-do

1. Go through `candidates_01-02.jpg` and fill `owner_decision` (approve or reject) for C01–C40.
2. Decide on the REVIEW tier, especially whether the V1 look is acceptable.
3. Choose how to fill the gaps listed in `COVERAGE.md`.
