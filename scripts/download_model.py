"""Pre-download the GGUF model from Hugging Face Hub."""

import os

from huggingface_hub import hf_hub_download

MODEL_REPO = "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive"
DEFAULT_MODEL_FILE = "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"


def main() -> None:
    filename = os.environ.get("MODEL_FILE", DEFAULT_MODEL_FILE)
    path = hf_hub_download(repo_id=MODEL_REPO, filename=filename)
    print(f"Downloaded to: {path}")


if __name__ == "__main__":
    main()
