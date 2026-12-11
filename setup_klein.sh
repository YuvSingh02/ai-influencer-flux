#!/bin/bash
# Mira on FLUX 3 Image Klein: one-time setup on a fresh Vast.ai ComfyUI GPU (ComfyUI >= 0.41, HF_TOKEN env var set).
# Your Hugging Face account must have accepted the FLUX Kommunity licence on:
#   https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy   (generation)
#   https://huggingface.co/black-forest-labs/flux-3-image-klein-base    (LoRA training)
# Needs the studio set up first (face gate, 40 approved photos, benchmark):  bash ai-influencer-studio/v5/setup_v5.sh
# Run:  bash setup_klein.sh > /workspace/setup_klein.log 2>&1      (~20 min, ~35 GB)
set -e
P=/venv/main/bin/python
$P - <<'EOF'
import os, shutil
from huggingface_hub import hf_hub_download
M = "/workspace/ComfyUI/models"; T = os.environ["HF_TOKEN"]; R = "black-forest-labs/flux-3-image-klein-comfy"
for f in ["vae/flux2-vae.safetensors", "text_encoders/qwen3vl_4b_bf16.safetensors",
          "diffusion_models/flux3-image-klein-bf16.safetensors",        # distilled: generation (16 steps)
          "diffusion_models/flux3-image-klein-base-bf16.safetensors",   # base: LoRA training
          "workflows/flux3_klein_bf16_mi2i.json", "LICENSE.md"]:
    dst = f"{M}/{f}" if not f.startswith(("workflows", "LICENSE")) else f"/workspace/klein/{f}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst): print("have", f); continue
    shutil.copy(hf_hub_download(R, f, token=T, local_dir="/workspace/hf_cache_klein"), dst); print("got", f, flush=True)
EOF
# Trainer: ai-toolkit (ostris, MIT; has FLUX 3 support) in its own venv so it cannot break ComfyUI's packages
mkdir -p /workspace/aitk && cd /workspace/aitk
[ -d ai-toolkit ] || git clone -q https://github.com/ostris/ai-toolkit
[ -d venv ] || python3 -m venv venv
venv/bin/pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -1
venv/bin/pip install -q -r ai-toolkit/requirements.txt 2>&1 | tail -1
# This repo's scripts next to the studio scripts
cd /workspace
if [ -d ai-influencer-flux/.git ]; then (cd ai-influencer-flux && git pull -q); else git clone -q https://github.com/YuvSingh02/ai-influencer-flux; fi
cp ai-influencer-flux/*.py /workspace/influencer/
echo "SETUP KLEIN DONE"
