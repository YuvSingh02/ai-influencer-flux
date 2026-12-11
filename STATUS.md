# Project status (handoff file)

Read this first in a new chat: "Read STATUS.md in YuvSingh02/ai-influencer-flux and continue."
Updated after every milestone.

## Business
- Mira: original AI influencer. v3 = her own Instagram. v4 = brand catalog (real products on Mira, plain white studio background).
- Later: reels (Wan 2.2 Animate), Fanvue (owner runs that side).
- Licences: owner uses free/non-commercial tools for testing; pays before revenue needs it.
  FLUX 3 Image Klein = FLUX Kommunity Licence: free commercial use under US$5M revenue (needs content filter + AI labels).

## Repos
| Where | What |
|---|---|
| github.com/YuvSingh02/ai-influencer-studio | Z-Image pipeline (v2-v5), face gate `v3/qc.py`, benchmark `v5/bench.py`, catalog `v4/` |
| github.com/YuvSingh02/ai-influencer-flux | Klein pipeline (`klein.py`) - this repo |
| HF yuvraj1205/mira-lora (private) | Z-Image LoRAs + the 40 approved photos `v2/dataset_v2` |
| HF yuvraj1205/mira-flux-lora (private) | Klein LoRA + Klein results (new) |

## Goal 1 (current): perfect photos - every angle, every emotion, same face/body
Pass: face gate >= 90% overall and >= 80% per angle; owner approves contact sheets. Then expressions/reels.

## Measured so far (20 fixed shots, face gate = SFace vs the 40 approved photos, pass >= 0.45)
| Variant | Face mean | Face pass | Variety | Notes |
|---|---|---|---|---|
| A_base Z-Image + v2 LoRA | 0.468 | 70% | 0.499 | current pipeline |
| C_pose Z-Image + ControlNet pose 0.8 | 0.437 | 40% | 0.547 | pose match 7%: ControlNet ignores the skeleton |
| C_pose10 pose 1.0 | 0.419 | 30% | 0.559 | pose match 8% |
| K_ref Klein + 3 whole reference photos | 0.554 | 95% | 0.601 | but copied selfie framing; gym background leaked in 5/20 |
| K_angles Klein + head-crop refs, 14 angles x 2 emotions | ~0.56 | 28/28 | - | almost ALL front-facing: Klein ignores side/back/low/high prompts |
| K_rot Qwen 2511 Multiple-Angles on Klein photos | - | 11/25 | - | camera really rotates, but face drifts, hair longer |

Owner by eye (Dec 11): Klein's Mira is NOT v2 Mira - narrower face, skinnier, smaller bust. Face gate (SFace) scored
Klein as high as the real photos -> the gate is too weak to judge identity alone; owner's eye is the final check.
Cause: prompt said "slim natural figure" (removed) + face-only refs carry no body.

Root cause found: the 40 training photos are almost all front-on, mild expressions
(1 profile, 1 three-quarter, 0 low/high angle, 1 laugh, 0 serious/surprised).

## Plan (updated Dec 11, 10:15 UTC)
1. NOW: train Mira LoRA on Klein Base from the 40 approved v2 photos (`train_klein.yaml`, ai-toolkit arch flux3,
   samples every 250 steps). Early stop if samples don't look like v2 Mira.
2. Side-by-side sheet: Klein + LoRA (+ face refs) vs Z-Image v2, same shots -> owner decides by eye.
3. If Klein matches v2: angles via Qwen Multiple-Angles rotation + face redraw with the LoRA, or Klein + LoRA prompts;
   build the angle x emotion set, owner approves, retrain once.
4. If Klein does not match v2: keep Z-Image v2 for identity; use rotation tool + v2 face redraw for angles.
5. Upgrade the face gate (stronger recognizer) - SFace alone missed the drift.

## GPU instance (Vast, changes each session)
- Jupyter terminal via cloudflare tunnel; runner `/workspace/runner.sh` runs `/workspace/cmd/*.sh` once each -> `.out`
- Work dir `/workspace/influencer` (studio scripts + klein.py), ComfyUI API on port 18188
- Fresh GPU: studio `v5/setup_v5.sh`, then `setup_klein.sh` from this repo
