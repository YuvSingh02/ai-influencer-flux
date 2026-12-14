# Shortlist split: training candidates vs generation-only guides (Dec 14, 2026)

**Status:** PROPOSED, not final.

**Rule applied:** identity consistency is never traded to fill a missing category. Identity here means:
- the face (C14 / C24 and the primaries);
- the approved **shoulder-length** hair;
- dark eyes;
- a C18-consistent body.

## Result

| Bin | Count | What it means |
|---|---|---|
| **TRAINING_CANDIDATE** | **1** (S0360) | may enter the training set after owner approval: identity (face, hair, eye colour) and body consistent with approved refs |
| **GUIDE** | 17 | generation-only: pose / camera angle / expression / framing reference (e.g. as a layout or pose guide). NEVER a training image and never an identity source |
| **EXCLUDED** | 12 | not needed: weaker duplicate seed of a kept guide |

Many guide faces do look like Mira. They are still kept out of training because:
- the chin-length bob would teach the wrong hair;
- the full-body set is slimmer than C18;
- a few faces are not identity-safe (S0347, S0351, S0362, S0363, S0715).

**When a guide is used for generation:** use it only for layout, pose or depth. Taking its pixels directly (low-denoise img2img) would copy the bob and the slim body.

## Files

| File | What |
|---|---|
| `shortlist_sheet_proposed.jpg`, `shortlist_sheet_review.jpg` | The earlier contact sheets |
| `faces_training_candidate.jpg`, `faces_guide.jpg`, `faces_excluded.jpg` | Face crops per bin |
| `faces/S<n>.jpg` | Individual face crop (512 px) |
| `full/S<n>.jpg` | Full-image preview |

Each crop and preview has a caption with:
- SFace (mean of 5, C14, C24);
- iris lightness (eye L);
- yaw;
- the bin and its reason.

Reasons are cut off in the image captions. The full text is in the table below and in `../shortlist.json`.

## Every image

| ID | Bin | Shot / pose / emotion | Reason |
|---|---|---|---|
| S0360 | TRAINING_CANDIDATE | three-quarter length (knees up) | seated on steps, high angle | big smile | Face matches the approved refs, shoulder-length hair, curvy build consistent with C18. Knee-up, feet not in frame. |
| S0334 | GUIDE | full body | low angle, standing | neutral | low-angle full-body framing; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair; body slimmer than C18 |
| S0347 | GUIDE | medium | slight turn, sidewalk, denim jacket | soft smile | over-the-shoulder walk, long hair; face small and drifts - not identity-safe |
| S0351 | GUIDE | close-up | three-quarter / near profile, cafe | soft smile | three-quarter cafe close-up, long hair; face reads lighter/Western - not identity-safe |
| S0356 | GUIDE | full body | low angle, standing outdoors | soft smile | low-angle outdoor full body; coat hides body; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair |
| S0362 | GUIDE | three-quarter length | seated on steps, high angle | smile | seated-on-steps pose, long hair; face less like C14/C24 (SFace 0.499) - not identity-safe |
| S0363 | GUIDE | close-up | front | angry | angry expression; face leans slightly Western - not identity-safe |
| S0372 | GUIDE | full body | full back view (no face) | - | full back view (no face); body/pose only; bob hair |
| S0383 | GUIDE | close-up | three-quarter, sunset beach | soft smile | three-quarter sunset close-up angle; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair |
| S0384 | GUIDE | full body | back three-quarter, looking over shoulder | neutral | back three-quarter over-the-shoulder pose; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair |
| S0390 | GUIDE | full body | front, standing, arms relaxed | neutral | front head-to-feet framing, arms relaxed, eye-level studio; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair; body slimmer than C18 |
| S0394 | GUIDE | full body | front, arms raised (stretch) | smile | arms-raised stretch pose; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair; body slimmer than C18 |
| S0397 | GUIDE | full body | walking toward camera | happy smile | walking toward camera, smiling; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair |
| S0401 | GUIDE | medium | high angle | soft smile | high camera angle; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair |
| S0404 | GUIDE | close-up | front | sad | sad expression close-up; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair |
| S0410 | GUIDE | full body | front standing | surprised | surprised expression, full body standing; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair |
| S0412 | GUIDE | full body | three-quarter, walking | soft smile | three-quarter walking pose; chin-length bob (approved Mira: shoulder-length) - training would teach the wrong hair |
| S0715 | GUIDE | full body | walking down stairs, high angle | smile | walking down stairs, high angle; V4-hybrid face - not identity-safe; crop top |
| S0333 | EXCLUDED | full body | low angle, standing | neutral | duplicate seed of S0334 (weaker or same use); bob hair |
| S0335 | EXCLUDED | full body | low angle | neutral | duplicate seed of S0334 (weaker or same use); bob hair |
| S0373 | EXCLUDED | full body | full back view (no face) | - | duplicate seed of S0372 (weaker or same use); bob hair |
| S0391 | EXCLUDED | full body | front, standing, arms relaxed | neutral | duplicate seed of S0390 (weaker or same use); bob hair |
| S0392 | EXCLUDED | full body | front, standing, arms relaxed | neutral | duplicate seed of S0390 (weaker or same use); bob hair |
| S0395 | EXCLUDED | full body | front, arms raised | smile | duplicate seed of S0394 (weaker or same use); bob hair |
| S0396 | EXCLUDED | full body | walking toward camera | smile | duplicate seed of S0397 (weaker or same use); bob hair |
| S0398 | EXCLUDED | full body | walking toward camera | smile | duplicate seed of S0397 (weaker or same use); bob hair |
| S0399 | EXCLUDED | medium | high angle | soft smile | duplicate seed of S0401 (weaker or same use); bob hair |
| S0402 | EXCLUDED | close-up | front | sad | duplicate seed of S0404 (weaker or same use); bob hair |
| S0409 | EXCLUDED | full body | front standing | surprised | duplicate seed of S0410 (weaker or same use); bob hair |
| S0413 | EXCLUDED | full body | three-quarter, walking | neutral | duplicate seed of S0412 (weaker or same use); bob hair |
