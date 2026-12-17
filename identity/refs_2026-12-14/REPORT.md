# Mira core identity: reference-selection report (Dec 14, 2026)

**Status: PROPOSED, pending owner approval.** This report sets Mira's core identity. It does not finalize the training dataset.

No images were generated, nothing was trained, no new models were used and no dataset was changed. The checks use the project's existing YuNet and SFace files.

## Inputs (owner decisions applied)

| Group | Candidates |
|---|---|
| Primary face references | C24 (V2/121), C02 (V2/007), C14 (V2/073), C01 (V2/001), C03 (V2/011) |
| Extra references | C18 (V2/095) body proportions, C09 (V2/062) side profile, C34 (V2/162) over the shoulder |
| Rejected by owner | C06, C07, C15, C16, C29, C32, **C33** (moved from hold), C36, C39 |
| On hold | C35, C38 |

## Measurements (script: `ref.py`; full table on HF: `ref_scores.csv`)

| Measure | How it is computed |
|---|---|
| SFace vs the 5 primaries | Cosine similarity to each primary. A primary is never compared with itself, so a primary's mean is over 4 and every other image's mean is over 5. Reported as mean, min and max. |
| Face geometry | Taken from the 5 YuNet landmarks and computed only when the face is near frontal (yaw < 0.15). The ratios are: eye distance / face width; nose drop / eye distance; mouth drop / eye distance; mouth width / eye distance; face box height / width. `geo_dev` is the mean absolute z-score against the primaries' median, using the spread of all frontal V2 faces. |
| Eye colour | Median CIELab colour of the darker half of a disc around each eye. `eye_dE5` is the distance (ΔE) from the primaries' median, Lab (9.8, 5.0, 5.0), which is dark brown. |
| Skin realism | Fine-texture energy in two cheek patches: the standard deviation of L minus a blurred L, on a 256 px face crop. `z_skin` near 0 matches the primaries. A strongly negative value means waxy or plastic skin; a strongly positive value means noise or harsh texture. `skin_dE5` is skin colour against the primaries. |
| Image quality | Laplacian variance on the face crop (`z_sharp`), face size in px, and the share of clipped highlights and shadows. |

## 1. Are the 5 primaries consistent with each other?

**Yes.** All 10 pairs score 0.553–0.685, with a mean of 0.601. That is well above the dataset gate (0.47) and above the V2 average against the 40 anchors (0.546).

| | C24 | C02 | C14 | C01 | C03 | Mean vs the other 4 |
|---|---|---|---|---|---|---|
| C24 | – | 0.566 | **0.685** | 0.601 | 0.618 | 0.618 |
| C02 | 0.566 | – | 0.659 | 0.569 | 0.590 | 0.596 |
| C14 | **0.685** | 0.659 | – | 0.602 | 0.563 | **0.627** |
| C01 | 0.601 | 0.569 | 0.602 | – | 0.553 | 0.581 |
| C03 | 0.618 | 0.590 | 0.563 | 0.553 | – | 0.581 |

| Ref | Geometry dev | Eye ΔE | Skin z | Sharp z | Notes |
|---|---|---|---|---|---|
| **C14** | **0.35** | 2.7 | −0.41 | 0.21 | **Best overall.** Highest SFace, closest geometry, dark eyes, natural texture. |
| **C24** | 1.04 | 4.6 | 0.00 | 0.00 | Second best. Nose and mouth drop are high (z 1.6 and 1.9), likely the slightly low selfie camera; 3.7% clipped highlights. |
| C02 | 0.95 | 6.6 | 1.22 | 0.12 | Smiling, so the mouth is wider (z 2.1). The geometry gap comes from the expression, not the identity. |
| C03 | 0.77 | 1.4 | **2.62** | −0.68 | Best eye-colour match. Cheek texture is high: freckles and train lighting, not waxy. Weakest SFace pair is C01–C03 at 0.553. |
| C01 | **0.06** | 10.3 | −0.24 | −1.12 | Geometry almost exactly at the median. The iris reads lighter (L 19.6) under warm bookstore light, and the face is the softest of the five. |

By eye (full-resolution sheets in `dataset/audit_2026-12-14/sheets`), all five are the same girl:
- round face, straight dark bangs to the shoulder, dark brown eyes, freckles;
- a natural phone-photo look with no waxy skin.

C01 and C02 wear the same burgundy top. If the references are used for production, the outfit can carry over.

## 2. Extra references

| Ref | SFace mean (min) | Verdict |
|---|---|---|
| C18 body | 0.606 (0.544) | Consistent face. Small face (186 px) and soft (sharp z −1.4), which is fine for a body reference. Full torso, leggings, standing, no anatomy defects. |
| C09 profile | 0.499 (0.445) | Passes by eye. SFace is a frontal model, so 0.50 for a real side profile is a good score, not a weak one. Geometry not computed (yaw 0.54). |
| C34 over-shoulder | 0.604 (0.573) | Consistent even at yaw 0.45. Its eye ΔE (20.5) and skin ΔE (36) are measurement errors, see §4. |

## 3. Other V2 candidates against the 5 primaries (owner rejects excluded from ranking)

| Rank | Cand | SFace mean | min | Geometry | Eye ΔE | Skin z | Comment |
|---|---|---|---|---|---|---|---|
| 1 | C11 | 0.605 | 0.532 | 1.41* | 5.3 | 0.62 | Full body walking; small face (149 px), so the geometry is unreliable. |
| 2 | C05 | 0.603 | 0.547 | 0.76 | 21.6† | −0.34 | Mirror flash glare. |
| 3 | C12 | 0.601 | 0.551 | 0.58 | 5.9 | −0.10 | Clean, consistent. |
| 4 | C21 | 0.593 | 0.546 | 0.82 | 5.5 | 1.71 | Darker gym light (skin ΔE 22). |
| 5 | **C38 (HOLD)** | 0.593 | 0.548 | 0.91 | 3.5 | −0.33 | The numbers support releasing it from hold. Owner's call. |
| 6 | C13 | 0.587 | 0.521 | 0.58 | 2.5 | 0.80 | Clean, consistent. |
| 7 | C04 | 0.587 | 0.506 | 0.69 | 10.3 | 0.55 | |
| 8 | C23 | 0.586 | 0.486 | 0.60 | 7.4 | −0.48 | |
| 9 | C20 | 0.582 | 0.527 | 0.69 | 8.9 | 0.98 | |
| 10 | C31 | 0.581 | 0.544 | 0.65 | 6.8 | 1.77 | Night shot, 15% crushed shadows. |
| 11 | C17 | 0.579 | 0.482 | 0.57 | 8.0 | 1.07 | |
| 12 | C19 | 0.572 | 0.512 | 0.82 | 9.3 | 0.54 | Sharpness z **3.25**, the highest. Looks over-sharpened; check by eye. |
| 13 | C40 | 0.572 | 0.497 | 0.53 | 1.1 | −0.30 | |
| 14 | C26 | 0.570 | 0.460 | 0.88 | 5.9 | −0.36 | **Soft face** (sharp z −1.7, 149 px). |
| 15 | C10 | 0.570 | 0.503 | 0.37 | 5.1 | −0.17 | |
| 16 | C22 | 0.553 | 0.503 | – | 8.7 | 1.14 | Small, soft face (161 px). |
| 17 | C37 | 0.553 | 0.529 | 0.96 | 10.5 | 1.09 | |
| 18 | C27 | 0.539 | 0.481 | – | 5.5 | 1.33 | Head tilted 13°. |
| 19 | C28 | 0.531 | 0.496 | 0.90 | 8.3 | 1.98 | |
| 20 | C30 | 0.511 | **0.444** | – | 4.2 | 1.13 | Weak against C02 (0.444). |
| 21 | C25 | 0.491 | **0.398** | 1.74 | 32.4† | **3.87** | **Most inconsistent.** Laughing three-quarter. Lowest match to C03; the squinted eyes break the eye and skin metrics. |
| 22 | **C35 (HOLD)** | **0.482** | **0.412** | 0.60 | 4.6 | 2.08 | **Lowest SFace** of all non-rejected images; weak against C14 (0.412) and C24 (0.446). Supports keeping it on hold or rejecting it. |
| – | C08 | 0.093† | – | – | – | – | Measurement invalid, see §4. Passes by eye. |

\* Unreliable because the face is small. † Measurement error, see §4.

Owner rejects, for reference only (no change made): C16 0.606, C36 0.597, C29 0.595, C32 0.588 (geometry 2.32), C07 0.575, C06 0.575, C33 0.573, C39 0.578 (skin ΔE 40, shadow), C15 0.507 (min 0.412). The numbers do not argue against any of the rejects.

## 4. Questionable measurements (do not trust these numbers)

1. **C08 SFace 0.093.** The detector locked onto the wrong face: 2 faces found, confidence 0.64. The phone covers half her face in the mirror. By eye she is Mira. Treat this as no measurement.
2. **C34 eye ΔE 20.5 and skin ΔE 36.** Over the shoulder, the cheek and iris discs land on hair and shadow. Not a real colour difference.
3. **C25 eye ΔE 32.4 and skin z 3.9.** Squinting while laughing puts the iris disc on eyelid skin.
4. **C05 eye ΔE 21.6.** Flash glare in the mirror.
5. **C01 eye ΔE 10.3.** Warm light lifts the iris reading. By eye the eyes are dark brown.
6. **Geometry is a weak signal.** YuNet gives only 5 points; the face box is not the jaw line; expression changes mouth width (C02); camera height changes the nose and mouth drop (C24). It is used only to flag, never to decide. It is not computed for yaw ≥ 0.15 (C09, C16, C22, C27, C30, C34).
7. **Skin texture z.** This metric cannot tell freckles from sensor noise. A high z (C03, C25, C35) is not a realism failure. No image is waxy: the lowest z is −0.48.
8. **Several images contain more than one face** (background passengers). The largest face was used, which was checked to be Mira in every image except C08.
9. **Small differences between means are not meaningful.** A primary's mean is over 4 references and every other image's mean is over 5, so the two kinds of mean are not exactly comparable. Differences under about 0.02 are noise.

## Recommendation (for approval)

- **Keep all 5 primaries.** They are mutually consistent.
- **Strongest anchors: C14, then C24.**
- **Weakest primaries: C01 and C03.** Their SFace means are tied at 0.581 and their pair is the weakest at 0.553. Both still pass. C03 is the best eye-colour match.
- **Keep the extras C18, C09 and C34.** C34 is unusually consistent for an angled view.
- **Inconsistent with the primaries: C35 (hold) and C25.** C30 and C26 are borderline (low minimum and a soft face).
- **Possibly release C38 from hold.** Its numbers match the primaries.

## Files

**GitHub** (`identity/refs_2026-12-14/`):
- `REPORT.md` (this report)
- `pairwise.csv`
- `ref.py`

**HF** (`yuvraj1205/mira-flux-lora/identity/refs_proposed_2026-12-14/`):
- `images/`: the 8 proposed references, byte-identical to V2 (sha256 checked)
- `references.json`: source references
- `ref_scores.csv`: every measurement for all 40
- `pairwise.csv`
- `ref_stats.json`
- `sheets/references.jpg` and `sheets/others_by_similarity.jpg`
