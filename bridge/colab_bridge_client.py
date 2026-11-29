#!/usr/bin/env python3
"""Pure-stdlib client for colab_bridge_server.py (Colab / Kaggle Cloudflare Tunnel bridge)."""
from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import os
import posixpath
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILES = (
    WORKSPACE_ROOT / ".bridge.env",
    Path.home() / ".colab_bridge.env",
)


def _load_env_creds() -> Tuple[Optional[str], Optional[str]]:
    url = os.environ.get("BRIDGE_URL") or os.environ.get("LOCAL_BRIDGE_URL")
    tok = os.environ.get("BRIDGE_TOKEN")
    if url and tok:
        return url.strip(), tok.strip()
    for env_path in DEFAULT_ENV_FILES:
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k in ("BRIDGE_URL", "LOCAL_BRIDGE_URL") and not url:
                    url = v
                elif k == "BRIDGE_TOKEN" and not tok:
                    tok = v
    return (url.strip() if url else None), (tok.strip() if tok else None)


class BridgeClient:
    """HTTP JSON client matching colab_bridge_server.py endpoints."""

    def __init__(self, base_url: str, token: str, timeout: float = 150.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
            "User-Agent": "colab-bridge-client/1.0",
        }
        data: Optional[bytes] = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Connection failed on {method} {path}: {exc.reason}") from exc

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health", timeout=20.0)

    def exec(
        self,
        cmd: str,
        cwd: Optional[str] = None,
        timeout: float = 120.0,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"cmd": cmd, "timeout": timeout}
        if cwd:
            payload["cwd"] = cwd
        return self._request("POST", "/exec", payload=payload, timeout=max(timeout + 15.0, 30.0))

    def upload_bytes(
        self,
        raw_bytes: bytes,
        remote_path: str,
        *,
        use_gzip: bool = True,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        data = gzip.compress(raw_bytes) if use_gzip else raw_bytes
        payload: Dict[str, Any] = {
            "path": remote_path,
            "b64_content": base64.b64encode(data).decode("ascii"),
            "gzip": use_gzip,
        }
        if mode:
            payload["mode"] = mode
        return self._request("POST", "/upload", payload=payload, timeout=180.0)

    def upload_file(
        self,
        local_path: Path,
        remote_path: str,
        *,
        use_gzip: bool = True,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.upload_bytes(
            local_path.read_bytes(),
            remote_path,
            use_gzip=use_gzip,
            mode=mode,
        )

    def start_job(
        self,
        job_id: str,
        cmd: str,
        *,
        cwd: Optional[str] = None,
        log_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"job_id": job_id, "cmd": cmd}
        if cwd:
            payload["cwd"] = cwd
        if log_path:
            payload["log_path"] = log_path
        return self._request("POST", "/start_job", payload=payload, timeout=30.0)

    def job_status(self, job_id: str, tail: int = 4000) -> Dict[str, Any]:
        q = urllib.parse.urlencode({"job_id": job_id, "tail": tail})
        return self._request("GET", f"/job_status?{q}", timeout=30.0)


def _iter_bundle_files(root: Path, include_dirs: Iterable[str]) -> Iterable[Tuple[Path, str]]:
    skip_names = {"__pycache__", ".pytest_cache", ".DS_Store", ".hf.env", ".bridge.env"}
    for sub in include_dirs:
        base = root / sub
        if not base.exists():
            continue
        if base.is_file():
            if base.name in skip_names or base.name.endswith(".env"):
                continue
            yield base, sub
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(part in skip_names or part.endswith(".pyc") for part in p.parts) or p.name.endswith(".env"):
                continue
            yield p, p.relative_to(root).as_posix()


def build_tar_gz_bundle(root: Path, include_dirs: Iterable[str]) -> Tuple[bytes, int]:
    """Pack training scripts, schemas, datasets, and deploy helpers into an in-memory .tar.gz."""
    buf = io.BytesIO()
    count = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for abs_path, rel_posix in _iter_bundle_files(root, include_dirs):
            tf.add(abs_path, arcname=rel_posix, recursive=False)
            count += 1
    return buf.getvalue(), count


def main(argv: Optional[list[str]] = None) -> int:
    env_url, env_tok = _load_env_creds()

    parser = argparse.ArgumentParser(description="Colab/Kaggle Bridge CLI Client")
    parser.add_argument("--url", default=env_url, help="Bridge URL (or set BRIDGE_URL)")
    parser.add_argument("--token", default=env_tok, help="Bridge Bearer token (or set BRIDGE_TOKEN)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Check bridge connectivity and remote CWD")

    p_exec = sub.add_parser("exec", help="Execute a synchronous bash command")
    p_exec.add_argument("cmd", help="Shell command to execute")
    p_exec.add_argument("--cwd", default=None)
    p_exec.add_argument("--timeout", type=float, default=120.0)

    p_up = sub.add_parser("upload", help="Upload a single local file (gzip-compressed)")
    p_up.add_argument("local_path")
    p_up.add_argument("remote_path")
    p_up.add_argument("--mode", default=None)

    p_bundle = sub.add_parser("upload-bundle", help="Upload training workspace bundle and extract remotely")
    p_bundle.add_argument("remote_dir", nargs="?", default="/content/next_egg_train")
    p_bundle.add_argument("--dirs", nargs="+", default=["schemas", "dataset", "train", "deploy", "space_app"])

    p_hf = sub.add_parser("sync-hf-env", help="Securely upload .hf.env (mode 600) without echoing secrets")
    p_hf.add_argument("remote_dir", nargs="?", default="/content/next_egg_train")

    p_job = sub.add_parser("start-job", help="Start a detached background job")
    p_job.add_argument("job_id")
    p_job.add_argument("cmd")
    p_job.add_argument("--cwd", default=None)
    p_job.add_argument("--log-path", default=None)

    p_stat = sub.add_parser("job-status", help="Inspect background job status and log tail")
    p_stat.add_argument("job_id")
    p_stat.add_argument("--tail", type=int, default=4000)

    p_wait = sub.add_parser("wait-job", help="Wait until background job exits and print final log")
    p_wait.add_argument("job_id")
    p_wait.add_argument("--poll", type=float, default=15.0)
    p_wait.add_argument("--tail", type=int, default=8000)

    args = parser.parse_args(argv)
    if not args.url or not args.token:
        print("Error: Provide --url/--token or set BRIDGE_URL and BRIDGE_TOKEN.", file=sys.stderr)
        return 2

    client = BridgeClient(args.url, args.token)

    if args.command == "health":
        res = client.health()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "exec":
        res = client.exec(args.cmd, cwd=args.cwd, timeout=args.timeout)
        if res.get("stdout"):
            print(res["stdout"], end="" if res["stdout"].endswith("\n") else "\n")
        if res.get("stderr"):
            print(res["stderr"], file=sys.stderr, end="" if res["stderr"].endswith("\n") else "\n")
        return int(res.get("returncode", 1))

    if args.command == "upload":
        res = client.upload_file(Path(args.local_path), args.remote_path, use_gzip=True, mode=args.mode)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "upload-bundle":
        bundle_bytes, n_files = build_tar_gz_bundle(WORKSPACE_ROOT, args.dirs)
        remote_dir = args.remote_dir.rstrip("/")
        archive_path = posixpath.join(remote_dir, "_bundle.tar.gz")
        # Upload tar.gz directly (already gzipped, so upload_bytes with use_gzip=False avoids double gzip)
        up_res = client.upload_bytes(bundle_bytes, archive_path, use_gzip=False)
        ex_res = client.exec(
            f"mkdir -p '{remote_dir}' && tar -xzf '{archive_path}' -C '{remote_dir}' && rm -f '{archive_path}' && ls -la '{remote_dir}'"
        )
        print(
            json.dumps(
                {
                    "ok": bool(up_res.get("ok") and ex_res.get("ok")),
                    "files_bundled": n_files,
                    "bundle_bytes": len(bundle_bytes),
                    "remote_dir": remote_dir,
                    "extract_stdout": ex_res.get("stdout", ""),
                    "extract_stderr": ex_res.get("stderr", ""),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if (up_res.get("ok") and ex_res.get("ok")) else 1

    if args.command == "sync-hf-env":
        hf_env_path = WORKSPACE_ROOT / ".hf.env"
        if not hf_env_path.is_file():
            print(json.dumps({"ok": False, "error": f"Missing {hf_env_path}"}), file=sys.stderr)
            return 1
        remote_dir = args.remote_dir.rstrip("/")
        remote_hf = posixpath.join(remote_dir, ".hf.env")
        client.exec(f"mkdir -p '{remote_dir}'")
        raw = hf_env_path.read_bytes()
        res = client.upload_bytes(raw, remote_hf, use_gzip=True, mode="600")
        print(
            json.dumps(
                {
                    "ok": bool(res.get("ok")),
                    "remote_path": remote_hf,
                    "bytes": len(raw),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if res.get("ok") else 1

    if args.command == "start-job":
        res = client.start_job(args.job_id, args.cmd, cwd=args.cwd, log_path=args.log_path)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "job-status":
        res = client.job_status(args.job_id, tail=args.tail)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "wait-job":
        while True:
            res = client.job_status(args.job_id, tail=args.tail)
            if not res.get("ok"):
                print(json.dumps(res, ensure_ascii=False, indent=2), file=sys.stderr)
                return 1
            if not res.get("running"):
                print(res.get("log_tail", ""))
                return int(res.get("returncode") or 0)
            time.sleep(max(1.0, args.poll))

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
