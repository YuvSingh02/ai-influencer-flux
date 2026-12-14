# Mira training data audit (Dec 14, 2026): method and criteria

**Status: CANDIDATE list only.** Nothing here is final until the owner approves every image by hand.

## Scope (read-only)

| Set | Source (private HF) | Images |
|---|---|---|
| V1 | `yuvraj1205/mira-lora/dataset/` | see `sources.json` |
| V2 | `yuvraj1205/mira-lora/v2/dataset_v2/` (the 40 approved photos) | 40 |
| V4 train | `yuvraj1205/mira-flux-lora/dataset/mira_v4_2026-12-13/train/` | see `sources.json` |
| V4 val | `yuvraj1205/mira-flux-lora/dataset/mira_v4_2026-12-13/val/` | see `sources.json` |

The audit only downloaded copies. It did not generate images, train anything, add models or change any existing dataset.

The face tools are the project's existing gate: OpenCV YuNet 2023mar for detection and SFace 2021dec for recognition, the same files as `ai-influencer-studio/v3/qc.py`.

Not audited in this pass:
- V3 and V3.1;
- the V4 generation pools (`gap_pilot`, `gap21`, `gap3`, `gap4`);
- `raw/`.

## Measurements (`audit2.py score` → `scores.csv`)

| Column | What it measures | How it is used |
|---|---|---|
| `id_mean` | Mean SFace cosine against the 40 approved V2 photos. V2 images are scored against the other 39. | Identity. Pass ≥ 0.47, which is the dataset threshold and the worst approved V2 photo. Applied only when the face is near frontal (`yaw` < 0.35). SFace is a frontal recogniser, so profiles score low even for the same person; those are judged by eye. |
| `id_max` | Best single match among the anchors. | Context only. |
| `yaw`, `pitch`, `roll` | Head pose from YuNet landmarks. `yaw` is the nose offset divided by eye distance: 0 is frontal, about 0.15–0.35 is three-quarter, 0.35 and above is near profile. | Angle coverage. |
| `face_px` | Face width in pixels. | Shot size. Faces under 60 px cannot be checked for identity. |
| `eye_L/a/b`, `eye_dE` | Iris colour: the median CIELab colour of the darker half of pixels in a disc around each eye landmark, compared with the V2 anchors' median (Delta E 76). | Flag only. Lighting moves this number, so every flag is confirmed on the face sheets. |
| `sharp_face`, `sharp_img` | Variance of the Laplacian on the face crop and on the whole image. | Flags blur or upscaling. Confirmed by eye. |
| `phash`, `dhash` | 64-bit perceptual hashes. | Duplicate detection (below). |

## Duplicate rule (`dups.json`)

A pair counts as a duplicate or near-duplicate if any of these holds:
- pHash Hamming distance ≤ 6;
- pHash distance ≤ 12 and face cosine ≥ 0.80;
- face cosine ≥ 0.90.

Each flagged pair is then looked at. Only the better image of each group is kept: the sharper one, or the one with better anatomy.

## Visual inspection (every image, numbered sheets)

`sheets/full_XX.jpg` holds 9 full images per sheet. `sheets/faces_XX.jpg` holds 30 face crops per sheet, with yaw and eye ΔE. Every image is checked for:

1. **Identity:** the same girl as V2 (face shape, nose, lips, brows). This is the deciding check for profile and three-quarter views.
2. **Body proportions:** consistent with V2. That means the same build and bust, normal limb length, a head-to-body ratio that fits the shot, and no stretched torso.
3. **Eye colour:** matches the V2 anchors. There must be no change of colour and no mismatch between the two eyes.
4. **Anatomy:**
   - hands with 5 fingers and no fused or extra fingers;
   - no merged limbs;
   - normal teeth;
   - symmetric eyes;
   - ears and neck correct.
5. **Photorealism:**
   - no plastic or waxy skin;
   - no painted or CGI look;
   - no warped background, text or mirror errors;
   - no heavy halos or upscale artifacts.

An image is a **candidate** only if it passes all five checks and is not a lesser duplicate. The rejection reason is the first failed check. `audit.csv` records every image with every score and its decision.

## Coverage (`COVERAGE.md`)

The kept candidates are counted by:
- head angle: frontal, three-quarter, profile, back;
- camera height: eye, low, high;
- shot: close-up, medium, full;
- pose and expression, read from the captions and checked by eye.

Gaps are listed so they can be planned. This audit does not fill them.
