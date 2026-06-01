#!/bin/bash
# Quick local launch (assumes deps already installed via uv sync + llama-cpp-python)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
uv run python app.py
