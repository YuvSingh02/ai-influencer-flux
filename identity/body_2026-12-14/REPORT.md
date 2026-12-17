# Mira body consistency review (Dec 14, 2026)

**Status:** PROPOSED. Waiting for owner approval.

**Rules followed:** read-only. Nothing was generated, nothing was trained, and no new models were used. No pose model was used. Downloading one would be a new model, so body landmarks were placed **by eye** on 5 % grid overlays (`annotations.json`). Only the existing YuNet face box was used, as the unit of size.

**Scope:** the 26 retained V2 candidates. That is the 40 candidates minus 10 rejected and 4 on hold. C18 is the starting reference.

## Method

| What | How |
|---|---|
| Landmarks | Placed on each image at the 5 % grid:<br>• shoulders: outer edges of the deltoids<br>• waist: narrowest point of the torso<br>• hips: widest point at seat level<br>• upper-arm thickness |
| Reading error | About ±1.5 % of image width per edge. That gives roughly ±0.15 on shoulder/face and ±0.05 on the body-internal ratios. |
| Ratios | **Shoulder ÷ face width** (head-relative), plus **waist ÷ shoulder**, **hip ÷ shoulder** and **waist ÷ hip** (within the body). Torso lengths are given in face heights. |
| Corrections | Each image records clothing (`clothing`) and camera (`camera`) and notes which numbers can be used (`valid`).<br>A close camera (selfie or mirror) makes the head and the nearest parts look bigger, so **shoulder ÷ face reads low** in close shots.<br>Ratios within the body, such as waist ÷ shoulder, are much less affected by camera distance. |

## Measurements (`body_scores.csv`; overlays on HF)

| Cand | Clothing / camera | Shoulder ÷ face w | Waist ÷ shoulder | Hip ÷ shoulder | Waist ÷ hip | Usable |
|---|---|---|---|---|---|---|
| **C18** | sports bra + leggings, chest height about 1.5 m, normal lens | **2.63** | **0.61** | **0.89** | **0.69** | **all** |
| C22 | swimsuit + sarong, close mirror | 2.95* | 0.73 | (0.97) | – | shoulder, waist |
| C31 | fitted crop cardigan, close and slightly above | 2.36* | 0.72 | – | – | yes, torso foreshortened |
| C10 | fitted strappy dress, very close mirror | 2.72 | – | – | – | shoulders and bust |
| C13 | fitted strappy dress, close selfie | 2.49 | – | – | – | shoulders |
| C37 | satin slip, close mirror | 2.58 | – | – | – | shoulders |
| C12 | ribbed turtleneck, seated mirror | 2.81 | – | – | – | approximate |
| C01 | fitted top, seated, close | 2.81 | – | – | – | approximate |
| C20 | shirt, close mirror | 2.65 | – | – | – | approximate |
| C05 | loose shirt + pleated trousers, mirror | 2.70 | (0.77) | (1.01) | – | shoulders only |
| C11 | bulky bomber jacket + jeans, about 3 m, walking | (3.82) | – | (0.65) | – | silhouette only |

\* C22: the face is turned (yaw 0.19), so the face box is narrower and the ratio reads high. C31: the camera is very close, so the head looks bigger and the ratio reads low.
Values in brackets are distorted by clothing.

Torso length (C18): shoulder line to waist is 1.42 face heights, and waist to hip is 0.81. C22 measures 1.53 and 0.76, and C31 measures 1.55. Those agree with C18 within the reading error.

**No body measurement possible**, because the torso is hidden or out of frame:
- coat or scarf: C03, C40
- hoodie: C04, C14, C38
- sweater or close-up framing: C09, C19, C34
- leaning forward or arm extended, which compresses or distorts the torso: C02, C17, C21, C23, C24, C27, C28

## Findings

1. **The body is consistent across all measurable images.**
   - Shoulder ÷ face is 2.36–2.95 in the 9 fitted or semi-fitted shots, with a median of about 2.65.
   - The spread follows camera distance and head turn, not a different body: the closest camera (C31) reads lowest and the turned face (C22) reads highest.
   - By eye, the build is the same in every shot:
     - full bust;
     - soft, rounded shoulders and upper arms;
     - a clearly narrower waist and wider hips (an hourglass shape);
     - a slightly soft stomach.
   - No image shows a slimmer or more athletic body.
2. **C18 is the only clean full-torso reference.** It is the only shot with fitted clothing, standing, at normal camera distance, with shoulders, waist and hips all visible. Its waist ÷ shoulder is 0.61 and its waist ÷ hip is 0.69. C22 and C31 read about 0.72, because a close camera, the arms beside the waist and the sarong all widen the waist reading. Hourglass shape confirmed.
3. **Clothing that hides the body:** coats, hoodies, a bomber jacket and loose shirts. These say nothing about body shape and should not be used to judge the body.
4. **Perspective warning:** Most retained images (about 20 of 26) are close selfies or mirror shots. Close lenses enlarge the head, bust and near arm, so the shot sizes are biased toward close range, and most images cannot be measured with confidence.

## Proposed body references (HF `identity/body_refs_proposed_2026-12-14/`)

| Rank | Cand | Use |
|---|---|---|
| 1 | **C18** | Primary body reference: proportions, waist and hips, arms, torso length |
| 2 | **C22** | Waist-to-hip shape in fitted swimwear. The hips are hidden by the sarong. |
| 3 | **C31** | Bust and waist in a fitted crop top, with bare midriff. Close-camera caveat. |
| 4 | **C10** | Shoulders and bust in a fitted dress. Close-mirror caveat. |
| 5 | **C11** | The only near-full-length view: overall height, gait, legs to the shins. The jacket hides the torso shape. |

The images are byte-identical V2 copies, sha256 checked (`body_refs.json`), and stored together with their overlays.

## Missing full-body views (none exist in the retained set)

1. **Head-to-feet front view, standing, in fitted clothing, at normal camera distance (about 2–3 m, lens 50 mm or longer).** This is the biggest gap. Without it, leg length, knees and feet are not defined at all.
2. **Full-body side profile**, left and right, to show bust, stomach and seat depth.
3. **Full-body back view** and **three-quarter back view**.
4. **Full-body three-quarter front view.**
5. **Seated full body** (chair, and floor cross-legged) and **walking toward the camera** in fitted clothes.
6. **Arms relaxed at the sides, with no phone.** In nearly every image an arm is raised or extended.
7. **Lower body:** hips, thighs and legs in fitted clothing. C18 stops at the thighs. C11 has the legs, but the jacket and walking pose obscure them.

**Note:** the V4 studio images covered these views, but they were rejected for identity and eye-colour drift (`dataset/audit_2026-12-14`). Their bodies also looked slimmer than C18. Filling these gaps needs new material, which is outside this read-only task.

## Files

**GitHub:** `identity/body_2026-12-14/`
- `body.py`: tooling
- `annotations.json`: the landmarks placed by eye
- `REPORT.md`

**HF:** `identity/body_refs_proposed_2026-12-14/`
- `images/`: the 5 proposed references
- `overlays/`: one image per measured candidate (11), with measurement lines drawn
- `body_scores.csv`
- `annotations.json`
- `body_refs.json`
- `sheets/body_overlays.jpg`
