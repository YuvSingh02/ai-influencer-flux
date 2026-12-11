# ai-influencer-flux

Mira (our original AI influencer) on **FLUX 3 Image Klein**, tested against the Z-Image pipeline in
[ai-influencer-studio](https://github.com/YuvSingh02/ai-influencer-studio). Models and results go to a **separate**
private Hugging Face repo, `yuvraj1205/mira-flux-lora` (the Z-Image LoRAs stay in `yuvraj1205/mira-lora`).

Where things stand right now: **[STATUS.md](STATUS.md)**.

## Why Klein

Industry practice for a consistent character is a "triple lock": a character LoRA (face + body), a face reference
(IP-Adapter / PuLID / InstantID) and pose control. Measured on Z-Image: no face reference exists for it and its pose
ControlNet ignored the skeleton (7% pose match). Klein (5.6B, Oct 2026) takes **up to 10 reference images natively**,
so Mira's real photos guide every image without InsightFace, and LoRAs can be trained on Klein Base with ai-toolkit.

## Run it (fresh GPU, copy-paste)

1. Vast.ai ComfyUI template (ComfyUI 0.41+), 48 GB GPU, `HF_TOKEN` env var set. Accept the FLUX Kommunity licence on
   `black-forest-labs/flux-3-image-klein-comfy` and `black-forest-labs/flux-3-image-klein-base` once.
2. Studio first (face gate, approved photos, benchmark shots):
   ```bash
   cd /workspace && git clone https://github.com/YuvSingh02/ai-influencer-studio && bash ai-influencer-studio/v5/setup_v5.sh > setup_v5.log 2>&1
   ```
3. Klein:
   ```bash
   cd /workspace && git clone https://github.com/YuvSingh02/ai-influencer-flux && bash ai-influencer-flux/setup_klein.sh > setup_klein.log 2>&1
   ```
4. Use it:
   ```bash
   cd /workspace/influencer
   python klein.py refs            # pick Mira's reference photos
   python klein.py bench K_ref     # 20-shot benchmark -> bench/K_ref/sheet.jpg + metrics.json
   python klein.py dataset 150     # every angle x emotion, gated -> dataset_k/sheets/*.jpg for review
   python klein.py select k003,k017   # keep the passing ones minus any you reject -> dataset_k/train
   ```

## Licences

| Part | Licence | Commercial use |
|---|---|---|
| FLUX 3 Image Klein (+ LoRAs trained on it) | FLUX Kommunity v1.0 | Free under US$5M annual revenue; content filter or review + AI labels required |
| Qwen3-VL text encoder, BFL reference code | Apache-2.0 | Yes |
| ai-toolkit | MIT | Yes |
| NudeNet, SFace/YuNet (OpenCV) | MIT / Apache | Yes |

All content is AI and labelled as AI. Instagram/brand content is clothed (safety gate deletes anything else).
