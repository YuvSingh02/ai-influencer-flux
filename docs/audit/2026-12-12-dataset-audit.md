# Dataset audit for a new Mira LoRA (2026-12-12, CPU only)

Sets: v2 (`mira-lora/v2/dataset_v2`), v3 (`v3/dataset_v3`), v3 top-up (`v3/dataset_v3b`, labelled "v3.1" in the first run - wrong, see below), Bank12 (`mira-flux-lora/bank/mira/validation`).
Script: `bank/audit.py`. Full per-image table, sheets: private HF `yuvraj1205/mira-flux-lora/audit/2026-12-12/`
(`report.json`, `coverage.md`, `combined_usable.jpg`, `combined_rejected.jpg`).

Identity test: studio face gate (SFace mean vs the 40 approved v2 photos), usable >= 0.47 (= worst approved v2 photo).
Head view from face landmarks; shot size, emotion, pose and camera height from captions (Bank12 from its run.json).
48 duplicate files were found (v3.1 reuses 48 v3 images) and are counted once.

## v3.1 discrepancy - resolved
- The first audit run treated `v3/dataset_v3b` as v3.1. That was wrong. `dataset_v3b` is the **v3 top-up**: the 48 v3
  images + 19 everyday-outfit images (67), used for the final v3 LoRA from step 3000
  (studio `CHANGELOG.md`, `docs/HF_MODEL_CARD.md`). Its 48 duplicates are the v3 images; 19 are unique (0 usable).
- The real **v3.1 dataset** (`dataset_v31` = the 40 v2 photos as anchor + gated new photos from `v31_new/`, built by
  `v3/build_v31.py`) was **never uploaded**. On HF only its scripts, settings, 2 checkpoints and contact sheets exist
  (`mira-lora/v3/v31/`, `sheets/v31_new_1.jpg`, `v31_new_2.jpg`). The individual new images were lost with the
  Dec 10 instance. Its anchor is v2, which is already included here; the new images can't be recovered at training
  quality from the sheets.
- In the tables below, "v3.1" means the v3 top-up (19 unique images).

## Summary
| Set | Unique images | Usable (>= 0.47) | Borderline 0.42-0.47 (owner's eye) |
|---|---|---|---|
| v2 | 40 | 40 | - |
| v3 | 48 | 16 | 22 |
| v3.1 | 19 | 0 | 2 |
| Bank12 | 24 | 8 (6 masters + 2 back views) | 3 (sad 0.445, surprised 0.438, sad/surprised seed a ~0.40) |
| **Total** | **131** | **64** | ~27 |

## Coverage of the 64 usable images
| Need (owner list) | Have | Gap |
|---|---|---|
| Front view | 55 | ok |
| Three-quarter view | 6 (5 v2, 1 v3) | **thin** - 13 more v3 three-quarter images are borderline (0.41-0.45) |
| Side / profile | 1 | **missing** (Bank12 side views 0.23: checker can't read profiles; owner's eye) |
| Back view | 2 (Bank12) | **thin** |
| Low angle | 0 | **missing** (2 v3 + 2 Bank12 exist, all fail the face gate) |
| High / top angle | 0 | **missing** (2 Bank12, fail) |
| Close-up / medium / full body | 23 / 16 / 25 | ok |
| Neutral / soft smile | ~53 | ok (too many - dataset is mostly calm, front-facing) |
| Happy / laughing / big smile | 2 | **missing** |
| Angry | 0 | **missing** |
| Sad | 0 | **missing** (Bank12 sad 0.445 borderline) |
| Surprised | 1 | **missing** |
| Standing / sitting / walking | 5 / 7 / 4 | thin (many v2 are selfies: 20 selfie / mirror selfie) |

## What this means
- Usable identity data = v2 (40) + 16 v3 + 8 Bank12: calm, front-facing, eye-level. A LoRA trained only on these will
  stay front-facing and calm (the same limit v2 has today).
- The missing categories are exactly the hard ones: side, low, high, strong emotions. Existing generations of these
  all fail the face gate, partly from real drift (v3 / v3.1 known drift) and partly because the checker cannot judge
  profiles and strong expressions.
- v3.1 adds nothing (0 usable; its 48 v3 images are duplicates).
- The ~27 borderline images (mostly v3 three-quarter and expression shots, Bank12 sad/surprised) are the cheapest
  possible additions: they need the owner's eye, not GPU.

## Owner decisions needed before any GPU spend
1. Review `combined_rejected.jpg` and pick borderline images that look like Mira (adds three-quarter and emotions for free).
2. Decide whether Bank12 angles (side, low, high) and emotions that look right by eye may be used despite their face scores.
3. For what is still missing after 1-2, choose how to create it (no generation until approved).

## Candidate selection for review (pushed to GitHub: `dataset/candidates_2026-12-12/`)
73 images, JPG previews (1024 px; full-resolution originals stay on private HF), with `selection.csv`
(group, source file, face score, view, shot, emotion, pose, camera height, reason) and `selection_sheet.jpg`.
| Group | Count | What | Owner action |
|---|---|---|---|
| A_core_v2 | 40 | approved v2 photos (identity anchor) | keep |
| B_v3_pass | 16 | v3 images with face >= 0.47 | check the body: v3 had body drift |
| C_bank12_pass | 4 | Bank12 masters (standing, sitting, close-up) + back view | check |
| D_bank12_eye | 8 | Bank12 three-quarter, side, low, high, happy, angry, sad, surprised (best seed each; face 0.16-0.45) | keep only if it looks like Mira |
| E_v3_borderline_3q | 5 | v3 three-quarter studio shots (face 0.41-0.44) | keep only if it looks like Mira |

If everything in A-E is kept: 58 front, 12 three-quarter, 2 side, 1 back, 1 low, 1 high; 30 close-up, 16 medium,
27 full body; one each of happy, angry, sad, surprised. Still thin or missing even then: side, back, low and high
angles; strong emotions (one example each is not enough for a LoRA); walking and sitting poses.

## Owner selection (2026-12-13) - 57 provisional + 4 on hold
Kept: A all 40; B d051, d070, d102, d112, l035; C all 4; D 04_s1041, 05_s1051, 09_s1091, 11_s1111, 12_s1121;
E d024, d034, d094. Hold: Bank12 07_s1070, 08_s1080; v3 d013, d044. Excluded: the other 12.
`dataset/candidates_2026-12-12/selection.csv` now has a `status` column (keep / hold / exclude) and, for every kept
image, labels re-checked by eye plus a corrected training caption. Shot sizes were wrong for many images: most v2
"full-body" captions are waist-up or thigh-up; only the 5 Bank12 studio shots show her head to feet.

### Coverage of the 57 (labels checked by eye)
| | Have | Target in 84 (72 train + 12 val) | Missing |
|---|---|---|---|
| Front | 46 | ~46 | 0 (enough) |
| Three-quarter | 6 | 14 | 8 |
| Side profile | 2 | 8 | 6 |
| Back / back three-quarter | 3 | 6 | 3 |
| Close-up / waist-up / thigh-up / full body | 12 / 34 / 6 / 5 | 14 / 36 / 10 / 24 | 2 / 2 / 4 / 19 |
| Low angle | 0 (hold: 1) | 6 | 6 |
| High angle | 5 (1 high + 4 slightly high) (hold: 1) | 8 | 3 |
| Neutral / soft smile / smile | 28 / 19 / 6 | enough | 0 |
| Laughing / happy | 2 | 6 | 4 |
| Angry | 0 | 4 | 4 |
| Sad | 1 | 4 | 3 |
| Surprised | 1 | 4 | 3 |
| Serious | 0 | 3 | 3 |
| Selfie / standing / sitting / walking | 23 / 24 / 9 / 1 | fewer selfies; walking 6, full-body sitting 4 | walking 5, sitting 3 |

### Gap: 27 new images (23 if all 4 held images are approved)
Each new shot covers several gaps at once (all on her v2 face and body; plain background or simple real scenes):
| # | Shot | Covers |
|---|---|---|
| 1-4 | full body walking: front, three-quarter, side, low angle | full body, walking, side, three-quarter, low |
| 5-6 | full body sitting: three-quarter, side | full body, sitting, angles |
| 7-9 | full body standing: back three-quarter looking over shoulder, high angle, low angle three-quarter | back, high, low |
| 10-12 | thigh-up: three-quarter laughing, side neutral, front serious | thigh-up, emotions, side |
| 13-16 | close-up: angry front, angry three-quarter, sad three-quarter, surprised three-quarter | strong emotions + angles |
| 17-19 | close-up side profile: neutral, soft smile, laughing | side profile |
| 20-22 | waist-up: angry front, sad front, serious three-quarter | strong emotions |
| 23-25 | high angle waist-up happy, high angle close-up neutral, low angle waist-up serious | camera height |
| 26-27 | full body back view standing, full body front low angle | back, low, full body |

Validation (12): proposed after the 84 are complete - one per main category (front, three-quarter, side, back,
low, high, close-up, full body, happy, angry, sad, surprised), never used in training.
No generation or training until the owner approves this list.
