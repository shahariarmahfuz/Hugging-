"""Download Lena v5 text-only config, tokenizer, and GGUF assets with retry logic."""

import os
import shutil
import time
from huggingface_hub import hf_hub_download

HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or None
ASSET_DIR = os.environ.get("MODEL_ASSETS_DIR", "/app/model_assets")
GGUF_REPO = os.environ.get("GGUF_REPO_ID", "Shahariar6566/next-egg-qwen35-4b-gguf")
GGUF_FILENAME = os.environ.get("GGUF_FILENAME", "next-egg-qwen35-4b-q4_k_m.gguf").strip()
CONFIG_REPO = os.environ.get("CONFIG_REPO_ID", "Shahariar6566/next-egg-qwen35-4b-text-bn-base")
TOKENIZER_PREFIX = os.environ.get("TOKENIZER_PREFIX", "").strip("/")

CONFIG_FILES = ["config.json"]
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
]


def download_with_retry(repo_id: str, filename: str, dest_dir: str, attempts: int = 6) -> str:
    last_err = None
    for idx in range(1, attempts + 1):
        try:
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=dest_dir,
                token=HF_TOKEN,
            )
        except Exception as exc:
            last_err = exc
            wait_s = min(30, 3 * idx)
            print(f"[download retry {idx}/{attempts}] {repo_id}/{filename} failed: {exc}; waiting {wait_s}s...")
            time.sleep(wait_s)
    raise RuntimeError(f"Failed downloading {repo_id}/{filename} after {attempts} attempts: {last_err}")


def main() -> None:
    os.makedirs(ASSET_DIR, exist_ok=True)
    print(f"Downloading Lena v5 configs from {CONFIG_REPO} -> {ASSET_DIR}", flush=True)

    for fn in CONFIG_FILES:
        download_with_retry(CONFIG_REPO, fn, ASSET_DIR)
        print(f"Downloaded config file: {fn}", flush=True)

    for fn in TOKENIZER_FILES:
        if TOKENIZER_PREFIX:
            src_path = download_with_retry(GGUF_REPO, f"{TOKENIZER_PREFIX}/{fn}", ASSET_DIR)
        else:
            src_path = download_with_retry(CONFIG_REPO, fn, ASSET_DIR)
        flat_dst = os.path.join(ASSET_DIR, os.path.basename(fn))
        if os.path.abspath(src_path) != os.path.abspath(flat_dst) and not os.path.exists(flat_dst):
            shutil.copy2(src_path, flat_dst)
        print(f"Downloaded tokenizer file: {fn}", flush=True)

    print(f"Downloading GGUF {GGUF_REPO}/{GGUF_FILENAME} ...", flush=True)
    gguf_local = download_with_retry(GGUF_REPO, GGUF_FILENAME, ASSET_DIR)
    print(f"All Lena v5 assets ready: gguf={gguf_local} ({os.path.getsize(gguf_local) // (1024 * 1024)} MB)", flush=True)


if __name__ == "__main__":
    main()
