# Qwen3.6-35B-A3B Chat — Vast.ai

Chat UI with **file uploads** and **persistent memory** (SQLite). Conversations and files survive page refreshes and server restarts.

## Files

| File            | Purpose                                       |
|-----------------|-----------------------------------------------|
| `app.py`        | Main Gradio chat UI                           |
| `db.py`         | SQLite storage (conversations, messages, files)|
| `file_utils.py` | Text extraction from uploaded files            |
| `pyproject.toml`| Dependencies and `uv` scripts                 |
| `setup.sh`      | One-command Vast.ai installer (uv + CUDA)      |
| `run.sh`        | Launch UI after deps are installed             |

## Quick Start on Vast.ai

1. **Rent a GPU** — any CUDA 12+ template, expose **port 7860**

   | Quant (MODEL_FILE)  | VRAM   | GPU examples             |
   |---------------------|--------|--------------------------|
   | `...IQ4_XS.gguf`    | ~19 GB | RTX 3090                 |
   | `...Q4_K_M.gguf`    | ~21 GB | RTX 4090, A5000 **(default)** |
   | `...Q6_K_P.gguf`    | ~31 GB | A6000, 2×RTX 3090        |
   | `...Q8_K_P.gguf`    | ~44 GB | A100, H100               |

2. **Upload all files** to the instance, then:
   ```bash
   chmod +x setup.sh && ./setup.sh
   ```

3. **Open** `http://<your-vast-ip>:7860`

### Local / manual (uv)

Requires [uv](https://docs.astral.sh/uv/). On a CUDA GPU host:

```bash
uv sync
CMAKE_ARGS="-DGGML_CUDA=on" uv pip install llama-cpp-python --no-cache-dir
uv run python scripts/download_model.py   # optional: pre-download GGUF
chmod +x run.sh && ./run.sh
```

Or: `uv run python app.py` after the same install steps.

## Features

- **Multiple conversations** — create, switch, delete chats from the sidebar
- **File uploads** — text, code, CSV, JSON, PDF all extracted and included in context
- **Persistent history** — everything stored in `chat_history.db` (SQLite)
- **Streaming** — token-by-token response streaming
- **Settings** — temperature, top-p, max tokens, system prompt per session

## Environment Variables

| Variable        | Default          | Description                       |
|-----------------|------------------|-----------------------------------|
| `MODEL_FILE`    | `...Q4_K_M.gguf` | GGUF quant to use                |
| `N_GPU_LAYERS`  | `-1`             | GPU layers (-1 = all)             |
| `N_CTX`         | `8192`           | Context window                    |
| `PORT`          | `7860`           | Web UI port                       |
| `SYSTEM_PROMPT` | (default)        | Default system prompt             |
| `DB_PATH`       | `chat_history.db`| SQLite database path              |
| `UPLOAD_DIR`    | `uploads/`       | Where uploaded files are stored   |

## Troubleshooting `llama-cpp-python` on Vast

If setup fails with **`CUDA::cublas` not found**, the template often has CUDA runtime but not full dev libraries. Re-run after pulling latest `setup.sh` — it tries **prebuilt cu124/cu125 wheels** first, then a source build with `libcublas-dev`.

Manual retry on the instance:

```bash
bash scripts/install_llama_cpp.sh
```

For a specific GPU architecture (e.g. RTX 4090 = 8.9):

```bash
export CMAKE_CUDA_ARCHITECTURES=89
bash scripts/install_llama_cpp.sh
```

Check GPU compute capability:

```bash
nvidia-smi --query-gpu=compute_cap --format=csv
```

## Data Persistence

All data lives in two places:
- `chat_history.db` — conversations, messages, file metadata
- `uploads/` — copies of uploaded files

Back these up if you want to keep your data when destroying the instance.
