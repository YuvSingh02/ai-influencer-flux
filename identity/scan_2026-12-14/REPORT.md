# Mira scan of all earlier generations: full body, angles, poses, emotions (Dec 14, 2026)

**Status:** PROPOSED shortlist, not final. Every image needs the owner's approval.

**Read-only.** I generated nothing, trained nothing, rented no GPU, used no new model and changed no dataset. Selected images were copied byte for byte into a new HF folder.

**What each image was compared against:**
- **Face:** the 5 approved primary references (C24, C02, C14, C01, C03).
- **Body:** the approved C18.

## Scope: 1,152 images from 26 groups

The groups come from both private HF repos. The V1, V2 and V4 training sets were already audited in `dataset/audit_2026-12-14`.

| Group(s) | Images | Verdict by eye (the deciding check) |
|---|---|---|
| **`bench_v2_raw` / `bench_v2_fixed`** (V2 LoRA benchmark, with and without the V2 face pass) | 168 | **The only useful source.** Most faces are East Asian Mira and SFace runs up to 0.64. Includes head-to-feet studio shots (front, low angle, walking, surprised, three-quarter, back), plus sad, high-angle and sunset close-ups. Caveat: the prompts forced a chin-length bob, except the `nohair` variants. |
| `hybrid` (V2/V4 hybrid run) | 59 | Mixed. 1 kept for REVIEW (S0715); the rest show V4 drift or failed earlier. |
| `week1` (v1-era content posts) | 30 | Close-ups only, plus 12 scenery slides. The face is the v1/v2 East Asian look with heavy glam makeup. Nothing full body. Not shortlisted. |
| `v1_raw`, `v1_samples` | 54 | V1 design look: narrow face, long hair, nose ring. Same verdict as the V1 audit. |
| `v2_samples` | 7 | Western drift: light eyes, bob. Reject. |
| `v3`, `v31`, `v3_samples` | 118 | **Western drift** throughout: grey or hazel eyes, eye L about 27 against 14 for V2, blunt bob. Reject. |
| `gap_pilot`, `gap21`, `gap3`, `gap4` (V4-build generations) | 367 | **Western drift**, same as the rejected V4 images. They cover every angle, emotion and pose, but not Mira. Reject. |
| `bench_s1500` to `bench_s3500` (V4 LoRA, with and without the face pass) | 288 | Mostly drift (SFace 0.39–0.45). A few faces look East Asian but are V4. Reject. |
| `bank12` | 24 | Drift; already rejected in the audit. |
| `v4_hair`, `v4_trainsamples` | 25 | Drift or contact sheets. Reject. |
| `design` | 12 | Concept faces (SFace 0.23). Not Mira V2. |

**Not scanned:**
- `production/qira_test`, because it is a different character (Qira, V4 LoRA);
- the epstein-video and identity copies;
- the depth-test maps.

**Tools:**
- Same measurements as `refs_2026-12-14`: SFace against the 5 primaries, iris colour, YuNet yaw and face size, and pHash duplicates against the approved V2 photos.
- `scan.py` and `sheet.py` regenerate the review sheets. Every one of the 1,152 images was viewed on them, and `scores.csv` holds every image's scores.

## Shortlist (HF `identity/scan_shortlist_2026-12-14/`, 30 images)

`S<n>` = row `n` in `scores.csv`. Unless noted otherwise, all of these are from the V2 benchmark with the V2 face pass and have a **chin-length bob**.

### PROPOSED (16)

| ID | Shot | Angle / pose | Emotion | Notes |
|---|---|---|---|---|
| **S0390** | full body | front, standing, arms relaxed | neutral | **Closest to the requested shot.** Black tee + grey leggings, grey studio. Body slimmer than C18. |
| S0392 | full body | same | neutral | 2nd seed |
| S0334, S0333 | full body | low angle, standing | neutral | Navy tee. Hips slightly fuller. |
| **S0397** | full body | walking toward camera | happy | Highest SFace in the scan (0.642). Body closest to C18 of the full-body set. |
| S0410, S0409 | full body | front, standing | surprised | Pink tee + jeans |
| S0412 | full body | three-quarter, walking | soft smile | |
| S0384 | full body | back three-quarter, over the shoulder | neutral | Curvy hips close to C18 |
| S0372 | full body | **full back** (no face) | – | Body-only reference. Bob. |
| S0356 | full body | low angle outdoors | soft smile | Trench coat hides the body |
| **S0360** | three-quarter length (knees up) | seated on steps, high angle | big smile | **Best overall identity and body match:** shoulder-length straight hair, East Asian face, curvy build like C18. Low-neck sundress, still non-explicit. Feet not in frame. |
| S0404 | close-up | front | sad | |
| S0401 | medium/full | high angle | soft smile | |
| S0383 | close-up | three-quarter, sunset | soft smile | |

### REVIEW (14), owner decides

| IDs | What | Why it is only REVIEW |
|---|---|---|
| S0391, S0335, S0396, S0398, S0413, S0373, S0402, S0399 | extra seeds of the shots above | Weaker duplicates |
| S0394, S0395 | arms raised (stretch) | Pose reference only |
| S0362 | long-hair steps, 3rd seed | |
| S0351 | three-quarter / near profile, cafe | |
| S0347 | denim jacket, sidewalk | |
| S0363 | **angry**, close-up | Only usable angry face; leans slightly Western |
| S0715 | hybrid, walking down stairs | Face from V4 + regen; crop top |

## Gaps still open (no existing image fills them)

1. **Hair:** every full-body candidate has a chin-length bob. Only the knee-up S0360 (and S0362) shows the approved shoulder-length hair.
2. **Body:** no full-body image matches C18. They are all slimmer, with a smaller bust and a straighter waist; the closest are S0397, S0410 and S0384. **A C18-consistent head-to-feet shot is still missing.**
3. **True side profile, full body,** with Mira's identity: none. The gap-pilot and hybrid profiles drift.
4. **Back view** with the approved hair: none. Only bob versions exist (S0372 and S0373).
5. **High angle / top-down, full body standing:** none. Only seated S0360 and medium S0401.
6. **Emotions in full body:**
   - none with Mira for angry, sad, serious, eyes closed, talking or laughing;
   - close-ups exist only for sad (S0404) and angry (REVIEW S0363).
7. **Poses:** none with identity for lying, kneeling, cross-legged, hands on hips, or leaning on a wall in full body.
8. **Natural daylight full body in fitted clothes:** nothing besides C11, where a jacket hides the body.

## Note on cause (for planning, nothing run)

- The V2 LoRA keeps Mira's face best when the prompt does **not** force a bob. The `nohair` variants (S0360, S0362) came out with her approved hair and a fuller body.
- The studio full-body shots used a bob and no body words, and came out slimmer.
- This supports the full-body plan in `../fullbody_plan_2026-12-14/PLAN.md`: give the shoulder-length hair, C18 body wording and identity anchors in the prompt. That plan is still waiting for approval.
