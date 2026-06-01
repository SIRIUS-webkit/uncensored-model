#!/bin/bash
# Install llama-cpp-python with CUDA on Vast.ai / Linux GPU hosts.
# Tries prebuilt wheels first (fast), then source build with dev libraries.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
    echo "error: uv not found. Run setup.sh from project root or install uv first." >&2
    exit 1
fi

UV_PIP=(uv pip install --upgrade --force-reinstall)

cuda_home() {
    if [[ -n "${CUDA_HOME:-}" && -d "${CUDA_HOME}" ]]; then
        echo "${CUDA_HOME}"
        return
    fi
    if [[ -d /usr/local/cuda ]]; then
        echo /usr/local/cuda
        return
    fi
    local newest
    newest="$(ls -d /usr/local/cuda-* 2>/dev/null | sort -V | tail -1 || true)"
    if [[ -n "${newest}" && -d "${newest}" ]]; then
        echo "${newest}"
        return
    fi
    echo ""
}

detect_cuda_arch() {
    if [[ -n "${CMAKE_CUDA_ARCHITECTURES:-}" ]]; then
        echo "${CMAKE_CUDA_ARCHITECTURES}"
        return
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        local cap
        cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
        if [[ -n "${cap}" ]]; then
            # 8.9 -> 89, 12.0 -> 120
            echo "${cap//./}"
            return
        fi
    fi
    echo "all-major"
}

verify_llama() {
    uv run python -c "from llama_cpp import Llama; print('llama-cpp-python OK')" >/dev/null 2>&1
}

echo "── Installing llama-cpp-python (CUDA) ──"

# 1) Prebuilt wheels (no compile; best for Vast templates with runtime CUDA only)
WHEEL_INDEXES=(cu124 cu125 cu122 cu121)
for cu in "${WHEEL_INDEXES[@]}"; do
    echo "  Trying prebuilt wheel index: ${cu} ..."
    if "${UV_PIP[@]}" llama-cpp-python \
        --index-url https://pypi.org/simple \
        --extra-index-url "https://abetlen.github.io/llama-cpp-python/whl/${cu}" \
        --index-strategy unsafe-best-match \
        >/tmp/llama-wheel-install.log 2>&1; then
        if verify_llama; then
            echo "  ✓ Installed from ${cu} wheel"
            exit 0
        fi
    fi
    echo "  (wheel ${cu} did not work, see /tmp/llama-wheel-install.log)"
done

# 2) Optional: CUDA dev libs for source build (fixes CUDA::cublas not found)
if command -v apt-get >/dev/null 2>&1; then
    echo "  Installing CUDA build dependencies (apt)..."
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq || true
    apt-get install -y -qq --no-install-recommends \
        build-essential cmake git pkg-config \
        libcublas-dev \
        2>/dev/null || true
    # Vast / NVIDIA images often use versioned package names
    for pkg in \
        cuda-cublas-dev-12-9 cuda-cublas-dev-12-8 cuda-cublas-dev-12-6 \
        cuda-libraries-dev-12-9 cuda-nvcc-12-9 \
        nvidia-cuda-toolkit; do
        apt-get install -y -qq --no-install-recommends "${pkg}" 2>/dev/null && break || true
    done
fi

CH="$(cuda_home)"
ARCH="$(detect_cuda_arch)"
echo "  Building from source (CUDA_HOME=${CH:-unset}, CMAKE_CUDA_ARCHITECTURES=${ARCH})..."

if [[ -n "${CH}" ]]; then
    export CUDA_HOME="${CH}"
    export CUDACXX="${CUDACXX:-${CH}/bin/nvcc}"
    export PATH="${CH}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CH}/lib64:${LD_LIBRARY_PATH:-}"
    CMAKE_PREFIX="-DCMAKE_PREFIX_PATH=${CH} -DCUDAToolkit_ROOT=${CH}"
else
    CMAKE_PREFIX=""
fi

export FORCE_CMAKE=1
export CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=${ARCH} ${CMAKE_PREFIX}"

if ! "${UV_PIP[@]}" llama-cpp-python --no-cache-dir; then
    echo ""
    echo "error: llama-cpp-python install failed." >&2
    echo "  - On Vast, use a CUDA 12.x template with ≥24GB VRAM." >&2
    echo "  - Set CMAKE_CUDA_ARCHITECTURES manually, e.g. export CMAKE_CUDA_ARCHITECTURES=89" >&2
    echo "  - Or install a full CUDA toolkit image, then re-run ./setup.sh" >&2
    exit 1
fi

verify_llama
echo "  ✓ Built llama-cpp-python from source"
