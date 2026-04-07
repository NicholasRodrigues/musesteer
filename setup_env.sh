#!/usr/bin/env bash
# setup_env.sh — Reproduce the MuseSteer Python environment on Apple Silicon (MPS).
# Usage: bash setup_env.sh
set -euo pipefail

cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"

echo "=== Step 1: Create virtual environment ==="
uv venv .venv --python 3.10
source .venv/bin/activate

echo "=== Step 2: Install core ML ==="
uv pip install torch==2.6.0 torchaudio==2.6.0

echo "=== Step 3: Install audiocraft (no-deps) + runtime deps ==="
uv pip install --no-deps audiocraft==1.3.0
uv pip install av einops "flashy>=0.0.1" "hydra-core>=1.1" hydra_colorlog julius \
    num2words sentencepiece "spacy>=3.6.1" huggingface_hub tqdm demucs librosa \
    torchmetrics encodec protobuf

echo "=== Step 4: Install SAE training deps ==="
uv pip install "sae-lens>=5.3.0" "transformer-lens>=2.11.0" jaxtyping accelerate

echo "=== Step 5: Install evaluation & labeling deps ==="
uv pip install "laion-clap>=1.1.6"
uv pip install "essentia>=2.1b6.dev1389"
uv pip install "essentia-tensorflow>=2.1b6.dev1389" tensorflow

echo "=== Step 6: Install GUI & visualization deps ==="
uv pip install gradio plotly umap-learn scikit-learn

echo "=== Step 7: Install utilities ==="
uv pip install omegaconf safetensors wandb datasets matplotlib pandas scipy soundfile

# Pin transformers to 4.44.x LAST — versions >= 4.45 have a sentencepiece/protobuf
# mutex crash on macOS (Darwin 25+). Must come after sae-lens/transformer-lens which
# may pull in newer versions.
uv pip install "transformers==4.44.2"

echo "=== Step 8: Create xformers stub ==="
.venv/bin/python patches/xformers_stub.py

echo "=== Step 9: Apply MPS patches ==="
.venv/bin/python patches/apply_mps_patches.py

echo ""
echo "=== Setup complete ==="
echo "Activate with:  source .venv/bin/activate"
echo "Set env var:    export PYTORCH_ENABLE_MPS_FALLBACK=1"
