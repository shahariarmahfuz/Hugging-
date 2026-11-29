#!/usr/bin/env python3
"""Launch Next Egg Qwen3.5-4B AI Chat Server cleanly on Kaggle CPU (4 vCPU, 30 GB RAM)
or Colab/Linux with prebuilt llama-server, DeltaNet slot-0 prefix caching, and optional public URL.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path


LLAMA_BIN_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b12760/llama-b12760-bin-ubuntu-x64.tar.gz"


def ensure_llama_server(install_dir: Path) -> Path:
    """Download prebuilt CPU llama-server binary if not already present."""
    bin_path = install_dir / "llama-server"
    if bin_path.is_file():
        return bin_path
    install_dir.mkdir(parents=True, exist_ok=True)
    tgz = install_dir / "llama.tar.gz"
    print(f"Downloading prebuilt llama-server from {LLAMA_BIN_URL} ...")
    urllib.request.urlretrieve(LLAMA_BIN_URL, tgz)
    with tarfile.open(tgz, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            member.name = os.path.basename(member.name)
            tf.extract(member, path=install_dir)
    tgz.unlink(missing_ok=True)
    bin_path.chmod(0o755)
    return bin_path


def ensure_gguf_and_tools(
    gguf_repo: str,
    gguf_filename: str,
    assets_dir: Path,
    hf_token: str,
) -> Path:
    """Download GGUF weights from Hugging Face Hub if absent."""
    from huggingface_hub import hf_hub_download

    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / gguf_filename
    if target.is_file():
        return target
    print(f"Downloading {gguf_filename} from {gguf_repo} ...")
    dl = hf_hub_download(
        repo_id=gguf_repo,
        filename=gguf_filename,
        local_dir=str(assets_dir),
        token=hf_token or None,
    )
    return Path(dl)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Next Egg AI server on Kaggle CPU (4 vCPU)")
    parser.add_argument("--gguf-repo", default=os.environ.get("GGUF_REPO_ID", "Shahariar6566/next-egg-qwen35-4b-gguf"))
    parser.add_argument("--gguf-filename", default=os.environ.get("GGUF_FILENAME", "next-egg-qwen35-4b-q4_k_m.gguf"))
    parser.add_argument("--assets-dir", type=Path, default=Path("/tmp/next_egg_assets"))
    parser.add_argument("--llama-dir", type=Path, default=Path("/tmp/llama_cpp_bin"))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("CPU_THREADS", "4")))
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--target-app-url", default=os.environ.get("DEFAULT_TARGET_APP_URL", "https://akotapoultry.eu.cc"))
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    llama_bin = ensure_llama_server(args.llama_dir)
    gguf_path = ensure_gguf_and_tools(args.gguf_repo, args.gguf_filename, args.assets_dir, hf_token)

    repo_root = Path(__file__).resolve().parents[1]
    space_dir = repo_root / "space_app"
    if not (space_dir / "chat_server.py").is_file():
        raise FileNotFoundError(f"Expected backed-up space_app/ under {repo_root}")

    env = dict(os.environ)
    env.update({
        "GGUF_PATH": str(gguf_path),
        "LLAMA_SERVER_BIN": str(llama_bin),
        "LLAMA_SERVER_PORT": "8081",
        "LLAMA_CTX_SIZE": "8192",
        "CPU_THREADS": str(args.threads),
        "OMP_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LD_LIBRARY_PATH": f"{args.llama_dir}:{env.get('LD_LIBRARY_PATH', '')}",
        "DEFAULT_TARGET_APP_URL": args.target_app_url,
        "CHAT_SERVER_HOST": "0.0.0.0",
        "CHAT_SERVER_PORT": str(args.port),
    })
    print(f"Starting Next Egg AI server on 0.0.0.0:{args.port} with CPU_THREADS={args.threads} ({gguf_path.name}) ...")
    return subprocess.call([sys.executable, str(space_dir / "chat_server.py")], cwd=str(space_dir), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
