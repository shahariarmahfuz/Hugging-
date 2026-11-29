#!/usr/bin/env python3
"""All-in-one Next Egg Qwen3.5-4B AI Chat UI + MCP Server launcher for Kaggle CPU (4 vCPU, 30 GB RAM).

Features:
- Works BOTH inside the cloned repo AND as a standalone single script pasted into a Kaggle Notebook cell.
- Reuses Hugging Face Space `space_app/` Chat UI (`ai_frontend`) & DeltaNet slot-0 prefix caching.
- Downloads prebuilt `llama-server` (`b12760` CPU x64) with preserved `.so` SONAME symlinks (zero build time).
- Auto-discovers `.gguf` inside `/kaggle/input` datasets or downloads cleanly from HF Hub.
- Auto-builds static Next.js Chat UI (`/` root mode) using existing Node or portable Node 22 tarball.
- Auto-exposes a live public HTTPS URL via `cloudflared` quick tunnel for phone/desktop browser access.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Optional


REPO_URL = "https://github.com/shahariarmahfuz/Hugging-.git"
LLAMA_BIN_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b12760/llama-b12760-bin-ubuntu-x64.tar.gz"
NODE_22_URL = "https://nodejs.org/dist/v22.14.0/node-v22.14.0-linux-x64.tar.xz"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
DEFAULT_GGUF_FILENAME = "next-egg-qwen35-4b-imatrix-q4_k_m.gguf"


def _ensure_repo_root() -> Path:
    """Locate repo root locally or auto-clone into Kaggle/Linux workspace when run standalone."""
    cand = Path(__file__).resolve().parents[1]
    if (cand / "space_app" / "chat_server.py").is_file() and (cand / "train" / "build_imatrix_quants.py").is_file():
        return cand

    clone_base = Path("/kaggle/working/next_egg_ai") if Path("/kaggle/working").is_dir() else Path("/tmp/next_egg_ai")
    if (clone_base / ".git").is_dir():
        print(f"Updating existing Next Egg repo in {clone_base} ...", flush=True)
        subprocess.run(["git", "-C", str(clone_base), "pull", "--ff-only"], check=False)
    else:
        print(f"Cloning Next Egg repo into {clone_base} ...", flush=True)
        clone_base.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(clone_base)], check=True)
    return clone_base


def _ensure_python_deps() -> None:
    """Install lightweight FastAPI/Uvicorn/HF Hub deps on fresh Kaggle images (no torch needed)."""
    needed = ("fastapi", "uvicorn", "pydantic", "huggingface_hub")
    missing = [pkg for pkg in needed if importlib.util.find_spec(pkg) is None]
    if missing:
        print(f"Installing lightweight runtime deps: {', '.join(missing)} ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def ensure_llama_server(install_dir: Path, repo_root: Path) -> Path:
    """Download prebuilt CPU llama-server binary and preserve .so SONAME symlinks."""
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from train.build_imatrix_quants import _download_extract_flat, _ensure_soname_symlinks

    bin_path = install_dir / "llama-server"
    if bin_path.is_file():
        _ensure_soname_symlinks(install_dir)
        bin_path.chmod(0o755)
        return bin_path

    install_dir.mkdir(parents=True, exist_ok=True)
    tgz = install_dir / "llama.tar.gz"
    print(f"Downloading prebuilt llama-server from {LLAMA_BIN_URL} ...", flush=True)
    _download_extract_flat(LLAMA_BIN_URL, install_dir, tgz)
    bin_path.chmod(0o755)
    return bin_path


def _node_major_version() -> int:
    """Return installed Node.js major version, or 0 if unavailable."""
    node_bin = shutil.which("node")
    if not node_bin:
        return 0
    res = subprocess.run([node_bin, "-v"], capture_output=True, text=True)
    m = re.search(r"(\d+)", res.stdout.strip())
    return int(m.group(1)) if m else 0


def _ensure_node_env(env: dict[str, str]) -> dict[str, str]:
    """Ensure Node >= 18 + npm exist on PATH (using official portable tarball if absent)."""
    if _node_major_version() >= 18 and shutil.which("npm"):
        return env

    node_root = Path("/tmp/node22")
    node_bin_dir = node_root / "bin"
    if not (node_bin_dir / "npm").is_file():
        txz = Path("/tmp/node22.tar.xz")
        print(f"Installing portable Node.js 22 for Next Egg Chat UI build ...", flush=True)
        urllib.request.urlretrieve(NODE_22_URL, txz)
        node_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(txz, "r:xz") as tf:
            for member in tf.getmembers():
                parts = Path(member.name).parts
                if len(parts) <= 1:
                    continue
                member.name = str(Path(*parts[1:]))
                tf.extract(member, path=node_root)
        txz.unlink(missing_ok=True)

    updated = dict(env)
    updated["PATH"] = f"{node_bin_dir}:{updated.get('PATH', '')}"
    return updated


def _build_chat_ui(space_dir: Path) -> None:
    """Build static Next Egg Chat UI (`space_app/ai_frontend/out`) served cleanly at `/`."""
    fe_dir = space_dir / "ai_frontend"
    if (fe_dir / "out" / "index.html").is_file():
        return
    if not (fe_dir / "package.json").is_file():
        return

    env = _ensure_node_env(dict(os.environ))
    env["NEXT_PUBLIC_BASE_PATH"] = ""
    env["NEXT_TELEMETRY_DISABLED"] = "1"
    print("Building Next Egg Chat UI static frontend (`/`) ...", flush=True)
    subprocess.run(["npm", "ci", "--no-audit", "--no-fund"], cwd=str(fe_dir), env=env, check=True)
    subprocess.run(["npm", "run", "build"], cwd=str(fe_dir), env=env, check=True)


def _resolve_hf_token(cli_token: str, repo_root: Path) -> str:
    """Resolve HF_TOKEN from CLI flag, env var, `.hf.env`, or Kaggle UserSecrets."""
    if cli_token.strip():
        return cli_token.strip()
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    hf_env = repo_root / ".hf.env"
    if hf_env.is_file():
        for raw_ln in hf_env.read_text(encoding="utf-8").splitlines():
            ln = raw_ln.strip()
            if ln.startswith("HF_TOKEN="):
                val = ln.split("=", 1)[1].strip()
                if val:
                    return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        tok = str(UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        if tok:
            return tok
    except Exception:
        pass
    return ""


def ensure_gguf_weights(
    gguf_repo: str,
    gguf_filename: str,
    assets_dir: Path,
    hf_token: str,
) -> Path:
    """Locate GGUF inside Kaggle `/kaggle/input` datasets first, or download from HF Hub."""
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for cand in kaggle_input.rglob(gguf_filename):
            if cand.is_file():
                print(f"Found local Kaggle Dataset weights: {cand}", flush=True)
                return cand

    from huggingface_hub import hf_hub_download

    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / gguf_filename
    if target.is_file():
        return target
    print(f"Downloading {gguf_filename} from {gguf_repo} ...", flush=True)
    try:
        dl = hf_hub_download(
            repo_id=gguf_repo,
            filename=gguf_filename,
            local_dir=str(assets_dir),
            token=hf_token or None,
        )
    except Exception as exc:
        if not hf_token:
            raise RuntimeError(
                f"Failed to download {gguf_repo}/{gguf_filename} without HF_TOKEN (private repo). "
                "Add HF_TOKEN to Kaggle Secrets (Add-ons -> Secrets) or pass --hf-token hf_..."
            ) from exc
        raise
    return Path(dl)


def _wait_local_health(port: int, server_proc: subprocess.Popen, timeout_sec: int = 600) -> dict:
    """Wait until FastAPI + llama-server report 200 on `/health` (covers prefix slot warmup)."""
    start = time.time()
    deadline = start + timeout_sec
    url = f"http://127.0.0.1:{port}/health"
    next_log = start + 30
    while time.time() < deadline:
        if server_proc.poll() is not None:
            raise RuntimeError(f"chat_server.py exited early with code {server_proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            pass
        now = time.time()
        if now >= next_log:
            print(f"Still initializing llama-server & DeltaNet slot warmup ({int(now - start)}s elapsed)...", flush=True)
            next_log = now + 30
        time.sleep(1.5)
    raise TimeoutError(f"Server did not become healthy on {url} within {timeout_sec}s")


def _start_cloudflared(port: int) -> tuple[subprocess.Popen, str]:
    """Download/start cloudflared quick tunnel via log file (no pipe deadlock) and return (proc, url)."""
    cf_bin = shutil.which("cloudflared") or "/tmp/cloudflared"
    cf_path = Path(cf_bin)
    if not cf_path.is_file():
        print("Downloading cloudflared for public HTTPS Chat UI URL ...", flush=True)
        urllib.request.urlretrieve(CLOUDFLARED_URL, cf_path)
        cf_path.chmod(0o755)

    cf_log = Path("/tmp/cloudflared.log")
    log_f = cf_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(cf_path), "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    log_f.close()
    url = ""
    deadline = time.time() + 45
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        txt = cf_log.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)", txt)
        if m:
            url = m.group(1)
            break
        time.sleep(0.5)
    return proc, url


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Next Egg AI Chat UI on Kaggle CPU (4 vCPU)")
    parser.add_argument("--gguf-repo", default=os.environ.get("GGUF_REPO_ID", "Shahariar6566/next-egg-qwen35-4b-gguf"))
    parser.add_argument("--gguf-filename", default=os.environ.get("GGUF_FILENAME", DEFAULT_GGUF_FILENAME))
    parser.add_argument("--assets-dir", type=Path, default=Path("/tmp/next_egg_assets"))
    parser.add_argument("--llama-dir", type=Path, default=Path("/tmp/llama_cpp_bin"))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("CPU_THREADS", "4")))
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--target-app-url", default=os.environ.get("DEFAULT_TARGET_APP_URL", "https://akotapoultry.eu.cc"))
    parser.add_argument("--mcp-api-key", default=os.environ.get("NEXT_EGG_MCP_KEY", ""), help="Optional pre-filled MCP key")
    parser.add_argument("--hf-token", default="", help="Optional HF token (also reads HF_TOKEN env or Kaggle Secrets)")
    parser.add_argument("--skip-ui", action="store_true", help="Skip building ai_frontend static UI (API-only mode)")
    parser.add_argument("--no-tunnel", action="store_true", help="Do not start cloudflared public HTTPS tunnel")
    args = parser.parse_args()

    repo_root = _ensure_repo_root()
    _ensure_python_deps()
    hf_token = _resolve_hf_token(args.hf_token, repo_root)
    llama_bin = ensure_llama_server(args.llama_dir, repo_root)
    gguf_path = ensure_gguf_weights(args.gguf_repo, args.gguf_filename, args.assets_dir, hf_token)

    space_dir = repo_root / "space_app"
    if not (space_dir / "chat_server.py").is_file():
        raise FileNotFoundError(f"Expected backed-up space_app/ under {repo_root}")
    if not args.skip_ui:
        _build_chat_ui(space_dir)

    target_base = args.target_app_url.strip().rstrip("/")
    env = dict(os.environ)
    env.update({
        "GGUF_PATH": str(gguf_path),
        "LLAMA_SERVER_BIN": str(llama_bin),
        "LLAMA_SERVER_PORT": "8081",
        "LLAMA_CTX_SIZE": "8192",
        "LLAMA_UBATCH_SIZE": "512",
        "CPU_THREADS": str(args.threads),
        "OMP_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LD_LIBRARY_PATH": f"{args.llama_dir}:{env.get('LD_LIBRARY_PATH', '')}",
        "DEFAULT_TARGET_APP_URL": target_base,
        "NEXT_EGG_MCP_URL": f"{target_base}/api/v1/mcp?profile=slm",
        "CHAT_SERVER_HOST": "0.0.0.0",
        "CHAT_SERVER_PORT": str(args.port),
    })

    if args.mcp_api_key.strip():
        key_file = Path("/tmp/next_egg_mcp_key.txt")
        key_file.write_text(args.mcp_api_key.strip() + "\n", encoding="utf-8")
        key_file.chmod(0o600)
        env["NEXT_EGG_MCP_KEY_FILE"] = str(key_file)

    print(
        f"Starting Next Egg AI server on 0.0.0.0:{args.port} "
        f"(CPU_THREADS={args.threads}, model={gguf_path.name}) ...",
        flush=True,
    )
    server_proc = subprocess.Popen(
        [sys.executable, str(space_dir / "chat_server.py")],
        cwd=str(space_dir),
        env=env,
    )
    cf_proc: Optional[subprocess.Popen] = None

    def _cleanup(*_args: object) -> None:
        for p in (cf_proc, server_proc):
            if p is not None and p.poll() is None:
                p.terminate()

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    try:
        health = _wait_local_health(args.port, server_proc, timeout_sec=600)
        print(f"Server healthy: {json.dumps(health, ensure_ascii=False)}", flush=True)
        if not args.no_tunnel:
            cf_proc, public_url = _start_cloudflared(args.port)
            if public_url:
                print("\n" + "=" * 68, flush=True)
                print("NEXT EGG AI CHAT UI IS LIVE ON KAGGLE CPU!", flush=True)
                print(f"OPEN URL : {public_url}", flush=True)
                print(f"HEALTH   : {public_url}/health", flush=True)
                print("NOTE     : First prefix warmup (~60-180s on 4 vCPU) runs in background;", flush=True)
                print("           then DeltaNet slot caching makes chat super responsive!", flush=True)
                print("=" * 68 + "\n", flush=True)
            else:
                print("[WARN] cloudflared started but no URL detected; serving locally on port", args.port, flush=True)
        return server_proc.wait()
    finally:
        _cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
