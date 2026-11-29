#!/usr/bin/env python3
"""Export fine-tuned Qwen3.5-4B LoRA checkpoint to text-only GGUF (Q4_K_M, Q5_K_M, Q6_K) & push to HF Hub."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def load_hf_env(env_path: Optional[Path] = None) -> None:
    """Load HF_* variables from `.hf.env` into `os.environ` without logging secrets."""
    target = env_path or (WORKSPACE_ROOT / ".hf.env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def ensure_gguf_build_deps() -> None:
    """Install cmake and libcurl4-openssl-dev on Debian/Ubuntu if missing (needed for llama.cpp GGUF build)."""
    need_cmake = shutil.which("cmake") is None
    need_curl = False
    if shutil.which("dpkg") is not None:
        res = subprocess.run(["dpkg", "-s", "libcurl4-openssl-dev"], capture_output=True)
        need_curl = res.returncode != 0
    if (need_cmake or need_curl) and shutil.which("apt-get") is not None:
        print("Installing cmake / build-essential / libcurl4-openssl-dev for llama.cpp GGUF export ...")
        subprocess.run(
            "apt-get update -qq && apt-get install -y -qq cmake build-essential libcurl4-openssl-dev >/dev/null",
            shell=True,
            check=False,
        )


_PRUNED_QWEN35_VOCAB_HASH = "d9e800a7297095ffa287548c5c5bef8b102cdeab24b831872515efa205705f1d"


def _patch_llama_cpp_pruned_qwen35(llama_root: Optional[Path] = None) -> None:
    """Register pruned Qwen3.5 text-only BPE pretokenizer hash in llama.cpp converter."""
    root = llama_root or (Path.home() / ".unsloth" / "llama.cpp")
    targets = [
        root / "conversion" / "base.py",
        root / "convert_hf_to_gguf.py",
        root / "unsloth_convert_hf_to_gguf.py",
    ]
    anchor = '            res = "qwen35"'
    patch_block = (
        anchor
        + f'\n        if chkhsh == "{_PRUNED_QWEN35_VOCAB_HASH}":\n'
        + '            res = "qwen35"'
    )
    for target in targets:
        if not target.is_file():
            continue
        txt = target.read_text(encoding="utf-8", errors="replace")
        if _PRUNED_QWEN35_VOCAB_HASH in txt:
            continue
        if anchor in txt:
            target.write_text(txt.replace(anchor, patch_block, 1), encoding="utf-8")


def _convert_and_quantize_no_mtp(out_dir: Path, quants: List[str]) -> List[Path]:
    """Fallback conversion for pruned text-only Qwen3.5 (no MTP tensors) using --no-mtp + llama-quantize."""
    llama_root = Path.home() / ".unsloth" / "llama.cpp"
    conv_py = llama_root / "unsloth_convert_hf_to_gguf.py"
    quant_bin = llama_root / "llama-quantize"
    if not conv_py.is_file() or not quant_bin.is_file():
        raise FileNotFoundError(f"Expected llama.cpp converter/quantizer under {llama_root}")

    _patch_llama_cpp_pruned_qwen35()
    f16_path = out_dir / "next-egg-qwen35-4b-f16.gguf"
    if not f16_path.is_file():
        subprocess.run(
            ["python3", "-u", str(conv_py), str(out_dir), "--outfile", str(f16_path), "--outtype", "f16", "--no-mtp"],
            check=True,
        )
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{llama_root}:{env.get('LD_LIBRARY_PATH', '')}"
    generated: List[Path] = []
    for q in quants:
        q_low = q.strip().lower()
        q_path = out_dir / f"next-egg-qwen35-4b-{q_low}.gguf"
        if not q_path.is_file():
            subprocess.run([str(quant_bin), str(f16_path), str(q_path), q_low.upper()], env=env, check=True)
        generated.append(q_path)
    if f16_path.is_file() and all(g != f16_path for g in generated):
        f16_path.unlink()
    return generated


def main() -> int:
    load_hf_env()

    parser = argparse.ArgumentParser(description="Export Qwen3.5-4B LoRA adapter to GGUF for llama.cpp / HF CPU")
    parser.add_argument("--lora-dir", type=Path, default=WORKSPACE_ROOT / "outputs" / "qwen35_4b_egg" / "final_lora")
    parser.add_argument(
        "--checkpoint-repo",
        default=os.environ.get("HF_CHECKPOINT_REPO", "Shahariar6566/next-egg-qwen35-4b-checkpoints"),
        help="HF Hub repo fallback if --lora-dir is missing locally",
    )
    parser.add_argument(
        "--checkpoint-subdir",
        default="checkpoint-180",
        help="Subdirectory inside --checkpoint-repo (e.g. checkpoint-180 or final_lora)",
    )
    parser.add_argument("--revision", default=None, help="Optional HF tag/commit (e.g. epoch-1-step-180-eval-0.0085)")
    parser.add_argument("--out-dir", type=Path, default=WORKSPACE_ROOT / "outputs" / "qwen35_4b_egg_gguf")
    parser.add_argument(
        "--quants",
        nargs="+",
        default=["q4_k_m", "q6_k"],
        help="One or more GGUF quantization methods (default: q4_k_m q6_k)",
    )
    parser.add_argument("--quant", default=None, help="Single-quant alias overriding --quants if specified")
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument(
        "--push-to-hub",
        default=os.environ.get("HF_GGUF_REPO", "Shahariar6566/next-egg-qwen35-4b-gguf"),
        help="Hugging Face repo id to upload GGUF (pass '' to skip upload)",
    )
    parser.add_argument("--public", action="store_true", help="Make target GGUF repo public instead of private")
    args = parser.parse_args()

    quants: List[str] = [args.quant] if args.quant else list(dict.fromkeys(args.quants))
    hf_token = os.environ.get("HF_TOKEN")
    lora_dir = args.lora_dir

    if not (lora_dir.is_dir() and any(lora_dir.iterdir())):
        ckpt_repo = (args.checkpoint_repo or "").strip()
        if not ckpt_repo:
            raise FileNotFoundError(f"LoRA directory not found: {lora_dir}")
        from huggingface_hub import snapshot_download

        sub = args.checkpoint_subdir.strip("/")
        dl_base = WORKSPACE_ROOT / "outputs" / "hub_lora_export"
        dl_base.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {sub}/ from {ckpt_repo} (revision={args.revision or 'main'}) ...")
        snapshot_download(
            repo_id=ckpt_repo,
            repo_type="model",
            revision=args.revision or "main",
            allow_patterns=[f"{sub}/*"],
            local_dir=str(dl_base),
            token=hf_token,
        )
        lora_dir = dl_base / sub
        if not lora_dir.is_dir():
            raise FileNotFoundError(f"{sub}/ not found in downloaded checkpoint repo {ckpt_repo}")

    ensure_gguf_build_deps()

    from huggingface_hub import HfApi
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(lora_dir),
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
        token=hf_token,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    quant_arg = quants if len(quants) > 1 else quants[0]
    print(f"Exporting GGUF ({quants}) to {args.out_dir} ...")
    _patch_llama_cpp_pruned_qwen35()
    try:
        model.save_pretrained_gguf(
            str(args.out_dir),
            tokenizer,
            quantization_method=quant_arg,
            max_shard_size="2GB",
            maximum_memory_usage=0.55,
        )
    except Exception as exc:
        print(f"[WARN] Standard save_pretrained_gguf failed ({exc}); running --no-mtp pruned Qwen3.5 GGUF fallback ...")
        _convert_and_quantize_no_mtp(args.out_dir, quants)

    gguf_files = sorted(
        gf for gf in args.out_dir.rglob("*.gguf")
        if "-f16.gguf" not in gf.name.lower() or any(q.lower() == "f16" for q in quants)
    )
    assert gguf_files, f"No .gguf file generated inside {args.out_dir}"
    for gf in gguf_files:
        size_gb = gf.stat().st_size / (1024 ** 3)
        print(f"Generated GGUF: {gf} ({size_gb:.2f} GB)")

    push_repo = (args.push_to_hub or "").strip()
    if push_repo:
        if not hf_token:
            raise RuntimeError("HF_TOKEN not set; cannot push GGUF to Hugging Face Hub.")
        api = HfApi(token=hf_token)
        api.create_repo(
            repo_id=push_repo,
            repo_type="model",
            private=not args.public,
            exist_ok=True,
        )
        print(f"Uploading {len(gguf_files)} GGUF files to HF Hub repo: {push_repo} ...")
        for gf in gguf_files:
            api.upload_file(
                path_or_fileobj=str(gf),
                path_in_repo=gf.name,
                repo_id=push_repo,
                repo_type="model",
                commit_message=f"Upload {gf.name} from {lora_dir.name}",
            )
        print("Upload complete!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
