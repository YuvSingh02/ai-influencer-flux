# Coverage report: candidate set (Dec 14, 2026)

**Status:** CANDIDATE. This set is not final. The owner must approve every image.

The candidate set is the **40 approved V2 photos**. These are the only images that passed every check: identity, body proportions, eye colour, anatomy and photorealism.

| Tier | V1 | V2 | V4 (train + val) | Total |
|---|---|---|---|---|
| CANDIDATE | 0 | 40 | 0 | **40** |
| REVIEW (owner decides) | 30 | 0 | 1 | 31 |
| DUPLICATE (exact copy of a V2 photo) | 0 | 0 | 40 | 40 |
| REJECT | 7 | 0 | 53 | 60 |
| **Images** | 37 | 40 | 94 | 171 |

## What the 40 candidates cover

The coverage counts below are based on two sources:
- the measured head turn (YuNet yaw);
- captions from `dataset/candidates_2026-12-12/selection.csv`, checked by eye.

| Dimension | Have | Count |
|---|---|---|
| Head angle (measured) | frontal | 33 |
| | slight turn | 4 |
| | three-quarter / profile | 3 |
| View (caption) | front | 36 |
| | three-quarter | 2 |
| | side profile | 1 |
| | back three-quarter (over the shoulder) | 1 |
| | **full back** | **0** |
| Camera height | eye level | 39 |
| | high | 1 |
| | **low** | **0** |
| Shot | medium | 26 |
| | close-up | 8 |
| | three-quarter length | 6 |
| | **full body, head to feet** | **about 1** (walking, #48) |
| Expression | neutral | 19 |
| | soft smile | 15 |
| | smile | 3 |
| | big smile | 2 |
| | laughing | 1 |
| | **surprised / sad / angry / serious / eyes closed / talking** | **0** |
| Pose | sitting | 16 |
| | standing | 14 |
| | mirror selfie | 12 |
| | arm-extended selfie | 11 |
| | chin on hand | 4 |
| | walking | 1 |
| | leaning | 1 |
| | **lying / kneeling / cross-legged / hands in action / running** | **0** |

## Missing (in order of priority for "every angle, every emotion")

1. **Side profiles (left and right) and full back view.** There is 1 profile and 0 backs.
2. **Low and high camera angles.** There are 0 low and 1 high.
3. **Emotions:**
   - surprised, sad, angry, serious, eyes closed and talking: 0 each;
   - laughing: 1;
   - big smile: 2.
4. **Full-body standing shots, head to feet, on a plain background.** This is needed for body proportion. The set has about 1.
5. **Poses:**
   - lying, kneeling, cross-legged and walking toward the camera;
   - hands doing something: hair, coffee, bag.
6. **Non-selfie framing.** 23 of 40 are mirror or arm-extended selfies, so the phone and arm pose is over-represented.

## REVIEW tier: could fill some gaps if the owner accepts the V1 look

The 30 V1 REVIEW images are high quality and photoreal. Their head and shot coverage is better than V2's:
- profiles: #16, #20;
- three-quarter views: #4, #5, #7, #9, #12, #14, #24, #29, #34;
- laughing or open-mouth expressions: #11, #15, #19, #28, #35;
- full-length shots: #17, #27, #28.

They show the V1 design, though: a narrower face, a slimmer build, long hair and sometimes a nose ring. Mixing them with V2 would pull the LoRA toward the V1 face and body. These numbers were read by eye from the sheets.

V4 #131 (bank12_06) is a back view with no face. Its body is close to V2, but the bob is shorter.

## Not usable for the gaps

The 53 new V4 images were made for these exact gaps: angles, emotions and full body. They failed identity and eye colour by eye:
- Western features;
- lighter hazel or grey-green eyes: iris L about 27 against about 14 for V2, and eye ΔE about 15 against about 5;
- a heavier brow;
- a short blunt bob.

SFace scored many of them at 0.45–0.53, but it was shown on Dec 11 to over-score look-alikes. The gaps above are still open.
