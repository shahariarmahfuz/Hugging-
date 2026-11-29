#!/usr/bin/env python3
"""Build domain-calibrated llama.cpp imatrix + GGUF variants (q4_0, q4_k_m, imatrix-q3_k_m, imatrix-iq4_xs)
from checkpoint-180 and benchmark both CPU speed (`llama-bench`) and Bengali tool-calling accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from train.eval_tool_calling import (  # noqa: E402
    _DIRTY_OOD_PROBES,
    args_match,
    load_hf_env,
    parse_tool_calls,
    resolve_lora_model_path,
)
from train.export_gguf import (  # noqa: E402
    _patch_llama_cpp_pruned_qwen35,
    ensure_gguf_build_deps,
)


def _render_qwen35_row(
    messages: List[Dict[str, Any]],
    openai_tools: List[Dict[str, Any]],
    enable_thinking: bool = False,
    add_generation_prompt: bool = False,
) -> str:
    """Import exact Space prompt formatter so training/calib/eval match 100%."""
    space_dir = WORKSPACE_ROOT / "space_app"
    if str(space_dir) not in sys.path:
        sys.path.insert(0, str(space_dir))
    from ai_server.model_engine import format_qwen35_chat_prompt

    return format_qwen35_chat_prompt(
        messages,
        openai_tools=openai_tools,
        enable_thinking=enable_thinking,
        add_generation_prompt=add_generation_prompt,
    )


def build_calibration_corpus(
    train_path: Path,
    val_path: Path,
    tools_path: Path,
    out_txt: Path,
    max_samples: int = 320,
) -> Path:
    """Build balanced Bengali + tool-call + assistant-reply calibration text for llama-imatrix."""
    bundle = json.loads(tools_path.read_text(encoding="utf-8"))
    openai_tools = bundle["openai_tools"]
    sys_prompt = bundle["system_prompt"]

    rows: List[Dict[str, Any]] = []
    for p in (val_path, train_path):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rows.append(json.loads(ln))

    # Mix short prompt+answer turns (heavy Bengali diversity) and full tool-call traces
    chunks: List[str] = []
    for idx, rec in enumerate(rows[:max_samples]):
        msgs = list(rec.get("messages") or [])
        if msgs and msgs[0].get("role") == "system":
            msgs[0] = {"role": "system", "content": sys_prompt}
        include_tools = (idx % 3 != 2)  # 2/3 tool-use + 1/3 plain Bengali prose balance
        rendered = _render_qwen35_row(
            msgs,
            openai_tools=openai_tools if include_tools else [],
            enable_thinking=bool(rec.get("enable_thinking", False)),
            add_generation_prompt=False,
        )
        chunks.append(rendered.strip())

    # Add raw user queries + expected Bengali answers standalone to avoid overfitting only XML syntax
    for rec in rows[:max_samples]:
        for m in rec.get("messages") or []:
            if m.get("role") in ("user", "assistant") and str(m.get("content") or "").strip():
                chunks.append(str(m["content"]).strip())

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
    print(f"Built calibration corpus: {out_txt} ({out_txt.stat().st_size / 1024:.1f} KB, {len(chunks)} chunks)")
    return out_txt


def _ensure_soname_symlinks(bin_dir: Path) -> None:
    """Create missing *.so.MAJOR and *.so symlinks when tar extraction flattens files."""
    for p in sorted(bin_dir.glob("*.so.*")):
        m = re.match(r"^(.+\.so\.\d+)\.\d+.*$", p.name)
        if not m:
            continue
        soname = bin_dir / m.group(1)
        if not soname.exists():
            soname.symlink_to(p.name)
        base_so = bin_dir / m.group(1).rsplit(".", 1)[0]
        if not base_so.exists():
            base_so.symlink_to(soname.name)


def _download_extract_flat(url: str, dest_dir: Path, tgz_path: Path) -> None:
    """Download tar.gz archive and extract regular files + symlinks cleanly into dest_dir."""
    import tarfile

    urllib.request.urlretrieve(url, tgz_path)
    with tarfile.open(tgz_path, "r:gz") as tf:
        for member in tf.getmembers():
            base = os.path.basename(member.name)
            if not base:
                continue
            target = dest_dir / base
            if member.isfile():
                member.name = base
                tf.extract(member, path=dest_dir)
            elif member.issym():
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(os.path.basename(member.linkname))
    tgz_path.unlink(missing_ok=True)
    _ensure_soname_symlinks(dest_dir)


def _find_or_build_llama_tools() -> Dict[str, Path]:
    """Locate or download prebuilt llama.cpp binaries (CUDA/Ubuntu x64 in ~15s, saving 25m compile!)."""
    candidates = [
        Path.home() / ".unsloth" / "llama.cpp",
        Path.home() / ".unsloth" / "llama.cpp" / "build" / "bin",
        Path("/opt/llama.cpp"),
        Path("/tmp/llama_b12760_bin"),
        Path("/tmp/llama.cpp/build/bin"),
        Path("/usr/local/bin"),
    ]
    needed = ("llama-quantize", "llama-imatrix", "llama-bench", "llama-server")
    found: Dict[str, Path] = {}
    for name in needed:
        which_p = shutil.which(name)
        if which_p:
            found[name] = Path(which_p)
            continue
        for base in candidates:
            cand = base / name
            if cand.is_file():
                found[name] = cand
                break

    if all(k in found for k in needed):
        for p in found.values():
            _ensure_soname_symlinks(p.parent)
        return found

    has_cuda = shutil.which("nvidia-smi") is not None or shutil.which("nvcc") is not None
    bin_dir = Path("/tmp/llama_b12760_bin")
    bin_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://github.com/ggml-org/llama.cpp/releases/download/b12760/llama-b12760-bin-ubuntu-cuda-12.8-x64.tar.gz"
        if has_cuda
        else "https://github.com/ggml-org/llama.cpp/releases/download/b12760/llama-b12760-bin-ubuntu-x64.tar.gz"
    )
    tgz = Path("/tmp/llama_b12760_tools.tar.gz")
    print(f"Downloading prebuilt llama.cpp tools from {url} ...", flush=True)
    try:
        _download_extract_flat(url, bin_dir, tgz)
        for name in needed:
            p = bin_dir / name
            if p.is_file():
                p.chmod(0o755)
        if all((bin_dir / n).is_file() for n in needed):
            run_env = {**os.environ, "LD_LIBRARY_PATH": f"{bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
            test_run = subprocess.run(
                [str(bin_dir / "llama-bench"), "--list-devices"],
                env=run_env,
                capture_output=True,
                text=True,
            )
            if has_cuda and test_run.returncode != 0:
                cudart_url = "https://github.com/ggml-org/llama.cpp/releases/download/b12760/cudart-llama-b12760-bin-ubuntu-cuda-12.8-x64.tar.gz"
                print(f"Downloading CUDA 12.8 runtime libs from {cudart_url} ...", flush=True)
                _download_extract_flat(cudart_url, bin_dir, tgz)
                test_run = subprocess.run(
                    [str(bin_dir / "llama-bench"), "--list-devices"],
                    env=run_env,
                    capture_output=True,
                    text=True,
                )
            if test_run.returncode == 0 and (not has_cuda or "CUDA" in (test_run.stdout + test_run.stderr)):
                print("llama.cpp prebuilt devices:", (test_run.stdout or test_run.stderr).strip(), flush=True)
                return {n: bin_dir / n for n in needed}
    except Exception as exc:
        print(f"[WARN] Prebuilt download/extract failed ({exc}); trying fallback...", flush=True)

    if has_cuda:
        cpu_url = "https://github.com/ggml-org/llama.cpp/releases/download/b12760/llama-b12760-bin-ubuntu-x64.tar.gz"
        try:
            _download_extract_flat(cpu_url, bin_dir, tgz)
            for name in needed:
                if (bin_dir / name).is_file():
                    (bin_dir / name).chmod(0o755)
            if all((bin_dir / n).is_file() for n in needed):
                return {n: bin_dir / n for n in needed}
        except Exception:
            pass

    ensure_gguf_build_deps()
    repo_dir = Path("/tmp/llama_cpp_imatrix")
    if not (repo_dir / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(repo_dir)],
            check=True,
        )
    build_dir = repo_dir / "build"
    subprocess.run(
        [
            "cmake", "-S", str(repo_dir), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DGGML_CUDA={'ON' if shutil.which('nvcc') else 'OFF'}",
            "-DLLAMA_CURL=OFF",
        ],
        check=True,
    )
    jobs = str(max(2, os.cpu_count() or 2))
    subprocess.run(["cmake", "--build", str(build_dir), "--target", *needed, "-j", jobs], check=True)
    return {name: build_dir / "bin" / name for name in needed}


def _ensure_f16_gguf(
    f16_path: Path,
    checkpoint_repo: str,
    checkpoint_subdir: str,
    revision: Optional[str],
    lora_dir: Path,
    max_seq_len: int,
    hf_token: Optional[str],
) -> Path:
    """Create or reuse F16 GGUF of checkpoint-180 via Unsloth merge + --no-mtp converter."""
    if f16_path.is_file():
        print(f"Reusing existing F16 GGUF: {f16_path}")
        return f16_path

    merged_dir = f16_path.parent / "merged_hf_16bit"
    has_merged_weights = (merged_dir / "config.json").is_file() and (
        (merged_dir / "model.safetensors.index.json").is_file()
        or (merged_dir / "model.safetensors").is_file()
        or any(merged_dir.glob("*.safetensors"))
    )
    if has_merged_weights:
        print(f"Reusing existing merged 16-bit HF weights: {merged_dir}", flush=True)
    else:
        resolved_lora = resolve_lora_model_path(
            str(lora_dir), checkpoint_repo, checkpoint_subdir, revision, hf_token
        )
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=resolved_lora,
            max_seq_length=max_seq_len,
            dtype=None,
            load_in_4bit=True,
            token=hf_token,
        )
        merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving merged 16-bit weights to {merged_dir} ...", flush=True)
        model.save_pretrained_merged(
            str(merged_dir),
            tokenizer,
            save_method="merged_16bit",
            maximum_memory_usage=0.55,
        )
        # Free GPU VRAM & 12 GB system RAM immediately before HF->GGUF conversion
        import gc
        import torch

        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    conv_candidates = [
        Path.home() / ".unsloth" / "llama.cpp" / "unsloth_convert_hf_to_gguf.py",
        Path("/tmp/llama_cpp_py/convert_hf_to_gguf.py"),
        Path("/tmp/llama_cpp_imatrix/convert_hf_to_gguf.py"),
    ]
    conv_py = next((p for p in conv_candidates if p.is_file()), None)
    if conv_py is None:
        py_repo = Path("/tmp/llama_cpp_py")
        if not (py_repo / ".git").is_dir():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(py_repo)],
                check=True,
            )
        conv_py = py_repo / "convert_hf_to_gguf.py"
        if (py_repo / "gguf-py").is_dir():
            subprocess.run(["python3", "-m", "pip", "install", "-q", "-e", str(py_repo / "gguf-py")], check=False)

    _patch_llama_cpp_pruned_qwen35(conv_py.parent)

    help_out = subprocess.run(["python3", str(conv_py), "--help"], capture_output=True, text=True)
    cmd = ["python3", "-u", str(conv_py), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"]
    if "--no-mtp" in (help_out.stdout + help_out.stderr):
        cmd.append("--no-mtp")
    subprocess.run(cmd, check=True)
    return f16_path


def _bench_cpu_gguf(bench_bin: Path, gguf_path: Path, threads: int = 4) -> Dict[str, Any]:
    """Run fast llama-bench on pure CPU (-ngl 0) measuring pp256 and tg48 tok/s."""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{bench_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        str(bench_bin),
        "-m", str(gguf_path),
        "-ngl", "0",
        "-t", str(threads),
        "-p", "256",
        "-n", "48",
        "-r", "1",
        "-o", "json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    rows = json.loads(res.stdout)
    pp = next((r for r in rows if r.get("n_prompt", 0) > 0), {})
    tg = next((r for r in rows if r.get("n_gen", 0) > 0), {})
    return {
        "cpu_threads": threads,
        "pp256_tok_s": round(float(pp.get("avg_ts") or 0.0), 2),
        "tg48_tok_s": round(float(tg.get("avg_ts") or 0.0), 2),
        "size_gib": round(gguf_path.stat().st_size / (1024 ** 3), 3),
    }


def _eval_gguf_accuracy(
    server_bin: Path,
    gguf_path: Path,
    test_file: Path,
    tools_file: Path,
    ngl: int = 99,
    limit: int = 0,
) -> Dict[str, Any]:
    """Evaluate exact Qwen3.5 tool-calling accuracy + OOD probes via ephemeral llama-server."""
    bundle = json.loads(tools_file.read_text(encoding="utf-8"))
    openai_tools = bundle["openai_tools"]
    sys_prompt = bundle["system_prompt"]
    rows = [json.loads(ln) for ln in test_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit and 0 < limit < len(rows):
        rows = rows[:limit]

    port = 18089
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{server_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    srv_log = Path("/tmp/llama_eval_server.log")
    srv_log_f = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(server_bin),
            "-m", str(gguf_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", "6144",
            "-ngl", str(ngl),
            "-np", "1",
            "--no-warmup",
        ],
        stdin=subprocess.DEVNULL,
        stdout=srv_log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
    srv_log_f.close()
    try:
        for _ in range(480):
            if proc.poll() is not None:
                tail = srv_log.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"llama-server failed to start on {gguf_path}:\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            tail = srv_log.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"llama-server health timeout on {gguf_path}:\n{tail}")

        def _complete(prompt: str, n_pred: int) -> List[Dict[str, Any]]:
            payload = {
                "prompt": prompt,
                "n_predict": n_pred,
                "temperature": 0.0,
                "cache_prompt": True,
                "id_slot": 0,
                "stop": ["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
                "stream": False,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = str(json.loads(resp.read().decode("utf-8")).get("content") or "")
            if "</think>" in raw and "<think>" not in raw:
                raw = f"<think>\n{raw}"
            return parse_tool_calls(raw)

        ood_passed = 0
        for probe in _DIRTY_OOD_PROBES:
            p_str = _render_qwen35_row(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": probe["text"]}],
                openai_tools=openai_tools,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            p_calls = _complete(p_str, 256)
            if not probe["expect_tool"]:
                ok = len(p_calls) == 0
            else:
                ok = len(p_calls) >= 1 and p_calls[0]["name"] == probe["expected_name"]
                if ok and "expect_arg" in probe:
                    ak, av = probe["expect_arg"]
                    ok = args_match({ak: av}, p_calls[0].get("arguments") or {})
            if ok:
                ood_passed += 1

        tool_ex = tool_name_ok = tool_args_ok = rest_ex = rest_ok = 0
        for rec in rows:
            msgs = rec["messages"]
            think = bool(rec.get("enable_thinking", False))
            prompt_str = _render_qwen35_row(
                msgs[:2], openai_tools=openai_tools, enable_thinking=think, add_generation_prompt=True
            )
            exp_calls = [tc["function"] for tc in (msgs[2].get("tool_calls") or [])]
            pred_calls = _complete(prompt_str, 512 if think else 256)
            if not exp_calls:
                rest_ex += 1
                if not pred_calls:
                    rest_ok += 1
            else:
                tool_ex += 1
                if len(pred_calls) == len(exp_calls) and all(
                    p["name"] == e["name"] for p, e in zip(pred_calls, exp_calls)
                ):
                    tool_name_ok += 1
                    if all(args_match(e["arguments"], p["arguments"]) for p, e in zip(pred_calls, exp_calls)):
                        tool_args_ok += 1

        return {
            "tool_name_accuracy": round(tool_name_ok / max(1, tool_ex), 4),
            "tool_args_accuracy": round(tool_args_ok / max(1, tool_ex), 4),
            "restraint_accuracy": round(rest_ok / max(1, rest_ex), 4),
            "dirty_ood_passed": ood_passed,
            "dirty_ood_total": len(_DIRTY_OOD_PROBES),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main() -> int:
    load_hf_env()
    parser = argparse.ArgumentParser(description="Create & benchmark imatrix GGUF variants on checkpoint-180")
    parser.add_argument("--work-dir", type=Path, default=WORKSPACE_ROOT / "outputs" / "imatrix_quants")
    parser.add_argument("--checkpoint-repo", default=os.environ.get("HF_CHECKPOINT_REPO", "Shahariar6566/next-egg-qwen35-4b-checkpoints"))
    parser.add_argument("--checkpoint-subdir", default="checkpoint-180")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--lora-dir", type=Path, default=WORKSPACE_ROOT / "outputs" / "qwen35_4b_egg" / "final_lora")
    parser.add_argument("--quants", nargs="+", default=["q4_0", "q4_k_m", "q3_k_m", "iq4_xs"])
    parser.add_argument("--cpu-threads", type=int, default=4, help="CPU threads to benchmark (4 = Kaggle CPU)")
    parser.add_argument("--eval-limit", type=int, default=0, help="0 = full 60-example test_eval.jsonl")
    parser.add_argument("--append-report", action="store_true", help="Merge results into existing quant_benchmark_report.json")
    parser.add_argument("--push-to-hub", default="", help="Optional HF GGUF repo id to upload winning GGUFs")
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    tools = _find_or_build_llama_tools()

    calib_txt = build_calibration_corpus(
        WORKSPACE_ROOT / "dataset" / "train.jsonl",
        WORKSPACE_ROOT / "dataset" / "val.jsonl",
        WORKSPACE_ROOT / "schemas" / "slm_tools.json",
        args.work_dir / "calib_corpus.txt",
    )

    f16_gguf = _ensure_f16_gguf(
        args.work_dir / "next-egg-qwen35-4b-f16.gguf",
        args.checkpoint_repo,
        args.checkpoint_subdir,
        args.revision,
        args.lora_dir,
        6144,
        hf_token,
    )

    imatrix_file = args.work_dir / "next-egg-qwen35-4b.imatrix"
    if not imatrix_file.is_file():
        imatrix_bin = tools["llama-imatrix"]
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{imatrix_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        has_cuda = shutil.which("nvidia-smi") is not None or shutil.which("nvcc") is not None
        cmd = [
            str(imatrix_bin),
            "-m", str(f16_gguf),
            "-f", str(calib_txt),
            "-o", str(imatrix_file),
            "-c", "2048",
            "--chunks", "64",
            "-ngl", "99" if has_cuda else "0",
            "-t", str(max(2, os.cpu_count() or 2)),
        ]
        print("Generating imatrix:", " ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)

    quant_bin = tools["llama-quantize"]
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{quant_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"

    report_path = WORKSPACE_ROOT / "schemas" / "quant_benchmark_report.json"
    results: List[Dict[str, Any]] = []
    if args.append_report and report_path.is_file():
        results = json.loads(report_path.read_text(encoding="utf-8"))
    new_rows: List[Dict[str, Any]] = []
    has_cuda = shutil.which("nvidia-smi") is not None or shutil.which("nvcc") is not None
    for q in args.quants:
        q_raw = q.strip().lower()
        explicit_imatrix = q_raw.startswith("imatrix-")
        q_low = q_raw[len("imatrix-"):] if explicit_imatrix else q_raw
        use_imatrix = explicit_imatrix or (q_low in ("q3_k_m", "iq4_xs", "q3_k_l", "iq3_m"))
        tag = f"imatrix-{q_low}" if use_imatrix else q_low
        out_gguf = args.work_dir / f"next-egg-qwen35-4b-{tag}.gguf"
        if not out_gguf.is_file():
            cmd = [str(quant_bin)]
            if use_imatrix:
                cmd.extend(["--imatrix", str(imatrix_file)])
            cmd.extend([str(f16_gguf), str(out_gguf), q_low.upper()])
            print("Quantizing:", " ".join(cmd), flush=True)
            subprocess.run(cmd, env=env, check=True)

        cpu_perf = _bench_cpu_gguf(tools["llama-bench"], out_gguf, threads=args.cpu_threads)
        print(f"CPU BENCH ({tag}):", json.dumps(cpu_perf, ensure_ascii=False), flush=True)
        acc = _eval_gguf_accuracy(
            tools["llama-server"],
            out_gguf,
            WORKSPACE_ROOT / "dataset" / "test_eval.jsonl",
            WORKSPACE_ROOT / "schemas" / "slm_tools.json",
            ngl=99 if has_cuda else 0,
            limit=args.eval_limit,
        )
        row = {"quant": tag, "path": str(out_gguf), **cpu_perf, **acc}
        results = [r for r in results if r.get("quant") != tag]
        results.append(row)
        new_rows.append(row)
        print("BENCH RESULT:", json.dumps(row, ensure_ascii=False), flush=True)
        report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Saved full comparison report to {report_path}")

    if args.push_to_hub.strip():
        if not hf_token:
            raise RuntimeError("HF_TOKEN missing for upload")
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        for row in new_rows:
            gf = Path(row["path"])
            api.upload_file(
                path_or_fileobj=str(gf),
                path_in_repo=gf.name,
                repo_id=args.push_to_hub.strip(),
                repo_type="model",
                commit_message=f"Upload {gf.name} ({row['tool_args_accuracy']} args acc, {row['tg48_tok_s']} tg tok/s)",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
