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

## Klein LoRA (Dec 11)
- `train_klein.yaml`: 40 approved v2 photos, rank 32, lr 4e-4 (1e-4 learned nothing by step 750), Klein Base.
- Checkpoint pick (6 shots, LoRA only, no refs): s1250 0.385, s1500 0.422, s1750 0.429, s2000 0.444 (still rising).
- Side-by-side `bench/K_compare_s2000`: Klein + LoRA + face refs = 0.54-0.62 face score, closest to real Mira;
  LoRA alone drifts; body still slimmer than v2 (Z-Image keeps the approved bust).
- HF yuvraj1205/mira-flux-lora: klein_v1/mira_klein_v1_s2000.safetensors + all bench sheets.

## Angles (Dec 11, 14:05 UTC) - same 3 start photos (close/half/full) x 10 camera rotations, then face fix
| Route | Face pass (gate) | By eye |
|---|---|---|
| K_anglepipe: Klein+LoRA s3500+refs -> Qwen Multiple-Angles -> Klein face fix | 12/26 (+6 full-body 0.55-0.59 failed only "small face") | real side, back, top-down, low angles; same girl |
| Z_anglepipe: Z-Image v2 -> Qwen -> v2 face pass | 5/26 | worse |
Klein route per view: 3/4 views, low, high and combos mostly 0.47-0.57; side profiles 0.24-0.45 (SFace is a frontal
recognizer - profiles score low even for the same person, judge by eye); back views have no face.
LoRA s3500 ~= s2000 (plateau). Body on Klein still slimmer than v2 - open issue.
Decision: Klein route for angles. HF: klein_v1/mira_klein_v1_s3500.safetensors + bench sheets.

## DIRECTION CHANGE (owner, Dec 11 15:00 UTC): stop trial and error, use proven workflows
Emotions test: 22/22 face pass, but Klein copied the reference photos' background + top (gym, cream top) into close-ups;
expressions mild. Cutting refs onto white was in test when stopped. Lesson: refs must be clean (white background).

New plan, two stages:
1. **Reference bank** - Mira from every angle + every emotion, built with a proven community workflow:
   KiraNugget's Multiview Character Sheet (Civitai 2564795, Qwen Image Edit, Apache 2.0): one photo -> front / 3/4 /
   side / back + expression close-ups. Input = her real approved v2 photos (keeps the v2 face AND body).
   Owner approves -> ~30-50 photos on clean backgrounds. (Download needs a Civitai login - owner downloads it.)
2. **Production** - Klein with up to 10 bank photos as references (chosen to match the angle/emotion asked) +
   v4 clothes tools (FASHN try-on / Qwen edit) for outfits. No new training needed to start; optional final LoRA on
   the bank later with ai-toolkit (standard recipe).

## Old plan (superseded) (updated Dec 11, 12:20 UTC) - owner: "do whatever is best, don't waste time"
1. RUNNING: LoRA resumed 2000 -> 3500; references now 3 face crops + 1 full-body photo (her figure).
2. Auto after training (`/workspace/after_train2.sh`): `klein.py compare 3500` + `klein.py anglepipe 3500`
   (Klein makes Mira -> Qwen Multiple-Angles rotates camera -> Klein face fix -> gates), uploads to HF.
3. Then emotions sheet; then angle x emotion set (owner approves) -> final LoRA once.
4. Fallback for body: Z-Image v2 photo -> Qwen rotation -> v2 face pass (no pasting between models).
## NEXT SESSION - start here (instance was destroyed Dec 11 ~15:10 UTC; everything is on GitHub + HF)
Owner gives: a fresh Vast GPU (ComfyUI template, 48 GB, HF_TOKEN env var) + the Civitai zip.
1. Owner: log in to civitai.com, download "KiraNugget's Multiview Character Sheet.zip"
   (https://civitai.com/models/2564795, needs login), keep it in Downloads.
2. Setup (copy-paste in the Jupyter terminal, ~40 min):
   ```bash
   cd /workspace && git clone https://github.com/YuvSingh02/ai-influencer-studio && bash ai-influencer-studio/v5/setup_v5.sh > setup_v5.log 2>&1
   git clone https://github.com/YuvSingh02/ai-influencer-flux && bash ai-influencer-flux/setup_klein.sh > setup_klein.log 2>&1
   ```
   (v5 setup = Z-Image + Mira v2 LoRA + 40 approved photos + Qwen 2511 + Multiple-Angles + face/safety gates.)
3. Load the KiraNugget workflow: install any custom nodes it lists (ComfyUI-Manager), check its models
   (Qwen Image Edit 2511 expected - already installed), convert to API format, wrap it as `bank.py`.
4. Run it on 3 approved v2 photos -> owner judges the sheets. If good: all good v2 photos -> reference bank
   (angles x emotions), owner approves, upload to HF `yuvraj1205/mira-flux-lora/bank/`.
5. Production: Klein + bank photos as references (on white) + v4 clothes tools. Optional later: LoRA on the bank.

Flow:
```
Mira v2 LoRA (Z-Image) / 40 approved photos
        -> KiraNugget character sheet (Qwen edit): front, 3/4, side, back, expressions
        -> owner approves -> REFERENCE BANK (HF)
        -> Klein (up to 10 bank refs) + clothes (FASHN / Qwen edit) -> posts, brand catalog
        -> later: Wan 2.2 Animate for reels
```

## Saved models / results
- HF yuvraj1205/mira-lora: Mira v2 LoRA (the approved Mira), 40 approved photos `v2/dataset_v2`.
- HF yuvraj1205/mira-flux-lora: Klein LoRA `klein_v1/mira_klein_v1_s2000|s3500.safetensors`, `klein_refs.json`,
  every test sheet of Dec 11 under `bench/` (A_base, C_pose, K_*, Z_anglepipe).

## GPU instance (Vast, changes each session)
- Jupyter terminal via cloudflare tunnel; runner `/workspace/runner.sh` runs `/workspace/cmd/*.sh` once each -> `.out`
- Work dir `/workspace/influencer` (studio scripts + klein.py), ComfyUI API on port 18188
- Fresh GPU: studio `v5/setup_v5.sh`, then `setup_klein.sh` from this repo
