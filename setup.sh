#!/bin/bash
# ╔══════════════════════════════════════════════════════════════════╗
# ║  Vast.ai Setup — Qwen3.6-35B-A3B Chat (uv + Gradio)             ║
# ║                                                                ║
# ║  Usage:   chmod +x setup.sh && ./setup.sh                     ║
# ║                                                                ║
# ║  Env vars you can override:                                    ║
# ║    MODEL_FILE   — GGUF filename (default: Q4_K_M, ~21 GB)     ║
# ║    N_GPU_LAYERS — layers to offload (default: -1 = all)        ║
# ║    N_CTX        — context length (default: 8192)               ║
# ║    PORT         — web UI port (default: 7860)                  ║
# ╚══════════════════════════════════════════════════════════════════╝

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
fi

echo ""
echo "══════════════════════════════════════"
echo "  Step 1/3: Sync Python deps (uv)"
echo "══════════════════════════════════════"

uv sync

echo ""
echo "  Installing llama-cpp-python (CUDA)..."
CMAKE_ARGS="-DGGML_CUDA=on" uv pip install llama-cpp-python \
    --upgrade --force-reinstall --no-cache-dir

echo ""
echo "══════════════════════════════════════"
echo "  Step 2/3: Pre-downloading model"
echo "══════════════════════════════════════"

MODEL_FILE="${MODEL_FILE:-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf}"
export MODEL_FILE
echo "Model file: $MODEL_FILE"

uv run python scripts/download_model.py

echo ""
echo "══════════════════════════════════════"
echo "  Step 3/3: Launching Chat UI"
echo "══════════════════════════════════════"
echo ""
echo "  Open http://<your-vast-ip>:${PORT:-7860}"
echo ""
echo "  Features:"
echo "    - Persistent chat history (SQLite)"
echo "    - File uploads (text, code, PDF)"
echo "    - Multiple conversations"
echo "    - Adjustable settings"
echo ""

uv run python app.py
