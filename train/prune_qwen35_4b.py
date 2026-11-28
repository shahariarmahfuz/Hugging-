"""Prune Qwen3.5-4B into a fast text-only + Bengali/English base model on HF Hub.

Strips:
  - All vision/video encoder weights (`model.visual.*`, 297 tensors)
  - Multi-Token Prediction weights (`mtp.*`, 15 tensors)
  - Non-Bengali / non-ASCII BPE vocabulary entries (e.g., CJK, Cyrillic, Arabic,
    other unrelated scripts) via lossless transitive BPE merge closure while
    preserving all 256 byte tokens, all ASCII + Bengali + partial UTF-8 tokens,
    all tokens seen in our dataset + tool schemas, and all 33 added special tokens.

Outputs a standard `Qwen3_5ForCausalLM` (`model_type="qwen3_5_text"`) checkpoint
and optionally pushes it to a private Hugging Face Hub repository so Colab T4
training downloads and loads a smaller, faster base model immediately.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]

KEEP_EXTRA_CODEPOINTS = {
    0x00A0,  # non-breaking space
    0x0964,  # Devanagari/Bengali danda '।'
    0x0965,  # double danda '॥'
    0x200C,  # ZWNJ
    0x200D,  # ZWJ
    0x2013,  # en-dash
    0x2014,  # em-dash
    0x2018,  # left single quote
    0x2019,  # right single quote
    0x201C,  # left double quote
    0x201D,  # right double quote
    0x2022,  # bullet
    0x2026,  # ellipsis
    0x09F3,  # Bengali rupee/taka sign '৳'
}


def load_hf_env(env_path: Optional[Path] = None) -> None:
    """Load HF_* variables from `.hf.env` into `os.environ` without overwriting existing env vars."""
    target = env_path or (WORKSPACE_ROOT / ".hf.env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def build_bpe_unicode_to_bytes() -> Dict[str, int]:
    """Return inverse of GPT-2 / Qwen2 `bytes_to_unicode()` mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def classify_bpe_token(token: str, u2b: Dict[str, int]) -> Tuple[str, bool]:
    """Classify a BPE token and decide whether to keep it unconditionally."""
    # Single-byte base alphabet (always keep all 256 bytes for lossless fallback)
    if len(token) == 1 and token in u2b:
        return "single_byte", True

    try:
        raw = bytes(u2b[ch] for ch in token)
    except KeyError:
        return "unknown_char", False

    if all(b < 128 for b in raw):
        return "ascii", True

    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        # Keep partial UTF-8 byte fragments so multi-byte Bengali BPE intermediates stay valid
        return "partial_utf8", True

    has_bn = False
    for ch in text:
        cp = ord(ch)
        if cp < 128 or cp in KEEP_EXTRA_CODEPOINTS:
            continue
        if 0x0980 <= cp <= 0x09FF:
            has_bn = True
            continue
        return "other_script", False

    return ("bengali" if has_bn else "extra_punct"), True


def iter_corpus_texts(dataset_files: Iterable[Path], tools_file: Path) -> Iterable[str]:
    """Yield every string from the SFT splits and MCP tool schemas."""
    if tools_file.is_file():
        yield tools_file.read_text(encoding="utf-8")

    for path in dataset_files:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for msg in row.get("messages", []):
                    for key in ("role", "content", "reasoning_content"):
                        val = msg.get(key)
                        if isinstance(val, str) and val:
                            yield val
                    if msg.get("tool_calls"):
                        yield json.dumps(msg["tool_calls"], ensure_ascii=False)
                    if msg.get("name"):
                        yield str(msg["name"])


def prune_tokenizer(
    raw_dir: Path,
    out_dir: Path,
    corpus_texts: List[str],
    align_multiple: int = 128,
) -> Tuple[List[int], Dict[int, int], int, Dict[str, Any]]:
    """Prune BPE vocabulary cleanly and write synchronized HF tokenizer files."""
    from tokenizers import Tokenizer

    tok_json_path = raw_dir / "tokenizer.json"
    tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
    orig_tokenizer = Tokenizer.from_file(str(tok_json_path))

    model_section = tj["model"]
    if model_section.get("type") != "BPE":
        raise RuntimeError(f"Expected BPE tokenizer, got {model_section.get('type')}")

    orig_vocab: Dict[str, int] = model_section["vocab"]
    orig_merges: List[List[str]] = [
        m if isinstance(m, list) else m.split(" ") for m in model_section["merges"]
    ]
    added_tokens: List[Dict[str, Any]] = tj.get("added_tokens", [])
    orig_bpe_len = len(orig_vocab)
    orig_added_len = len(added_tokens)

    u2b = build_bpe_unicode_to_bytes()
    category_counts: Counter = Counter()
    kept_tokens: Set[str] = set()

    for tok in orig_vocab:
        cat, keep = classify_bpe_token(tok, u2b)
        category_counts[cat] += 1
        if keep:
            kept_tokens.add(tok)

    # Guarantee every token actually emitted on our corpus + schemas is retained
    before_corpus_len = len(kept_tokens)
    corpus_tok_ids: Set[int] = set()
    id_to_orig_tok = {idx: tok for tok, idx in orig_vocab.items()}
    for txt in corpus_texts:
        enc = orig_tokenizer.encode(txt, add_special_tokens=False)
        for tid in enc.ids:
            if tid in id_to_orig_tok:
                corpus_tok_ids.add(tid)
                kept_tokens.add(id_to_orig_tok[tid])

    added_from_corpus = len(kept_tokens) - before_corpus_len

    # Transitive BPE merge closure: if left + right is kept, both left & right must be kept
    closure_rounds = 0
    changed = True
    while changed:
        changed = False
        closure_rounds += 1
        for left, right in orig_merges:
            merged = left + right
            if merged in kept_tokens:
                if left not in kept_tokens and left in orig_vocab:
                    kept_tokens.add(left)
                    changed = True
                if right not in kept_tokens and right in orig_vocab:
                    kept_tokens.add(right)
                    changed = True

    # Sort kept BPE tokens by original ID so relative ordering & IDs stay monotonic
    kept_bpe_items = sorted(((orig_vocab[t], t) for t in kept_tokens), key=lambda x: x[0])
    new_vocab: Dict[str, int] = {}
    keep_old_ids: List[int] = []
    old_to_new: Dict[int, int] = {}

    for new_id, (old_id, tok) in enumerate(kept_bpe_items):
        new_vocab[tok] = new_id
        keep_old_ids.append(old_id)
        old_to_new[old_id] = new_id

    # Filter merges cleanly preserving original priority order
    new_merges: List[List[str]] = [
        [left, right]
        for left, right in orig_merges
        if left in new_vocab and right in new_vocab and (left + right) in new_vocab
    ]

    # Append all added special tokens sequentially after the kept BPE tokens
    new_added_tokens: List[Dict[str, Any]] = []
    sorted_added = sorted(added_tokens, key=lambda x: int(x["id"]))
    for offset, entry in enumerate(sorted_added):
        old_id = int(entry["id"])
        new_id = len(new_vocab) + offset
        updated = dict(entry)
        updated["id"] = new_id
        new_added_tokens.append(updated)
        keep_old_ids.append(old_id)
        old_to_new[old_id] = new_id

    new_raw_vocab_len = len(new_vocab) + len(new_added_tokens)
    new_vocab_size = ((new_raw_vocab_len + align_multiple - 1) // align_multiple) * align_multiple

    # 1. Write tokenizer.json
    new_tj = dict(tj)
    new_tj["model"] = dict(model_section)
    new_tj["model"]["vocab"] = new_vocab
    new_tj["model"]["merges"] = new_merges
    new_tj["added_tokens"] = new_added_tokens
    (out_dir / "tokenizer.json").write_text(
        json.dumps(new_tj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 2. Write vocab.json (BPE base vocab matching HF Qwen2Tokenizer convention)
    (out_dir / "vocab.json").write_text(
        json.dumps(new_vocab, ensure_ascii=False),
        encoding="utf-8",
    )

    # 3. Write merges.txt
    with (out_dir / "merges.txt").open("w", encoding="utf-8") as mf:
        mf.write("#version: 0.2\n")
        for left, right in new_merges:
            mf.write(f"{left} {right}\n")

    # 4. Write added_tokens.json
    added_map = {entry["content"]: entry["id"] for entry in new_added_tokens}
    (out_dir / "added_tokens.json").write_text(
        json.dumps(added_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 5. Update tokenizer_config.json (strip processor_class so HF loads text-only tokenizer)
    tc_path = raw_dir / "tokenizer_config.json"
    tc = json.loads(tc_path.read_text(encoding="utf-8"))
    tc.pop("processor_class", None)
    new_decoder: Dict[str, Any] = {}
    for entry in new_added_tokens:
        new_decoder[str(entry["id"])] = {
            "content": entry["content"],
            "lstrip": entry.get("lstrip", False),
            "normalized": entry.get("normalized", False),
            "rstrip": entry.get("rstrip", False),
            "single_word": entry.get("single_word", False),
            "special": entry.get("special", False),
        }
    tc["added_tokens_decoder"] = new_decoder
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 6. Copy special_tokens_map.json and chat_template.jinja unchanged
    for fname in ("special_tokens_map.json", "chat_template.jinja"):
        src_f = raw_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, out_dir / fname)

    # Verify exact BPE equivalence & decode match against original tokenizer across ALL corpus texts + probe strings
    pruned_tok = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    probes = [
        "নগদ বিক্রি ৬৮২৭ টি ডিম, সাদা ৬৯৮ টি ৬৯২৬ টাকা, বাকিগুলা লাল ডিম।\n",
        "Aslam aaj 500 ta lal dim nise 5000 taka total, ৳৫০০০ অ্যাড করে দাও।\n",
        "<tool_call>\n<function=record_egg_sale>\n<parameter=egg_type>red</parameter>\n</function>\n</tool_call>",
        "<think>\nহিসাব যাচাই করছি: ৬৮২৭ - ৭৬ - ৬৯৮ = ৬০৫৩ টি।\n</think>",
    ]
    checked_strings = 0
    for txt in [*corpus_texts, *probes]:
        orig_enc = orig_tokenizer.encode(txt, add_special_tokens=False)
        pruned_enc = pruned_tok.encode(txt, add_special_tokens=False)
        if pruned_enc.tokens != orig_enc.tokens:
            raise AssertionError(
                f"Tokenizer token mismatch! orig={orig_enc.tokens[:20]} vs pruned={pruned_enc.tokens[:20]}"
            )
        orig_dec = orig_tokenizer.decode(orig_enc.ids, skip_special_tokens=False)
        pruned_dec = pruned_tok.decode(pruned_enc.ids, skip_special_tokens=False)
        if pruned_dec != orig_dec:
            raise AssertionError(
                f"Tokenizer decode mismatch! sample={txt[:120]!r} vs decoded={pruned_dec[:120]!r}"
            )
        checked_strings += 1

    tok_stats = {
        "orig_bpe_vocab": orig_bpe_len,
        "orig_added_tokens": orig_added_len,
        "orig_merges": len(orig_merges),
        "kept_bpe_vocab": len(new_vocab),
        "kept_added_tokens": len(new_added_tokens),
        "kept_merges": len(new_merges),
        "raw_total_tokens": new_raw_vocab_len,
        "padded_vocab_size": new_vocab_size,
        "category_counts": dict(category_counts),
        "corpus_unique_tokens_seen": len(corpus_tok_ids),
        "extra_from_corpus": added_from_corpus,
        "merge_closure_rounds": closure_rounds,
        "roundtrip_verified_strings": checked_strings,
    }
    return keep_old_ids, old_to_new, new_vocab_size, tok_stats


def build_text_only_config(
    raw_config_path: Path,
    out_config_path: Path,
    old_to_new: Dict[int, int],
    new_vocab_size: int,
) -> Dict[str, Any]:
    """Flatten multimodal Qwen3.5 config to pure `Qwen3_5ForCausalLM` (`qwen3_5_text`)."""
    src = json.loads(raw_config_path.read_text(encoding="utf-8"))
    text_cfg = dict(src["text_config"])
    text_cfg.pop("mtp_num_hidden_layers", None)
    text_cfg.pop("mtp_use_dedicated_embeddings", None)

    old_eos = text_cfg.get("eos_token_id")
    if isinstance(old_eos, list):
        text_cfg["eos_token_id"] = [old_to_new[int(x)] for x in old_eos if int(x) in old_to_new]
    elif old_eos is not None and int(old_eos) in old_to_new:
        text_cfg["eos_token_id"] = old_to_new[int(old_eos)]

    old_pad = text_cfg.get("pad_token_id")
    if old_pad is not None and int(old_pad) in old_to_new:
        text_cfg["pad_token_id"] = old_to_new[int(old_pad)]

    text_cfg["architectures"] = ["Qwen3_5ForCausalLM"]
    text_cfg["model_type"] = "qwen3_5_text"
    text_cfg["vocab_size"] = new_vocab_size
    if "transformers_version" in src:
        text_cfg["transformers_version"] = src["transformers_version"]

    out_config_path.write_text(
        json.dumps(text_cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return text_cfg


def prune_safetensor_shards(
    raw_dir: Path,
    out_dir: Path,
    keep_old_ids: List[int],
    new_vocab_size: int,
) -> Dict[str, Any]:
    """Stream safetensors shard-by-shard, dropping visual/MTP tensors and slicing embeddings."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    idx_path = raw_dir / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx_data["weight_map"]

    # Group tensor keys by source shard in sorted shard order
    shard_to_keys: Dict[str, List[str]] = {}
    dropped_counts = Counter()
    orig_param_count = 0

    for tensor_name, shard_name in weight_map.items():
        if tensor_name.startswith("model.visual."):
            dropped_counts["visual"] += 1
            continue
        if tensor_name.startswith("mtp."):
            dropped_counts["mtp"] += 1
            continue
        if not tensor_name.startswith("model.language_model."):
            dropped_counts["other"] += 1
            continue
        shard_to_keys.setdefault(shard_name, []).append(tensor_name)

    keep_idx_tensor = torch.tensor(keep_old_ids, dtype=torch.long)
    pad_rows = new_vocab_size - len(keep_old_ids)

    sorted_shards = sorted(shard_to_keys.keys())
    total_out_shards = len(sorted_shards)
    new_weight_map: Dict[str, str] = {}
    kept_tensor_count = 0
    kept_param_count = 0
    total_size_bytes = 0
    pruned_embed_shape: Optional[List[int]] = None
    orig_embed_shape: Optional[List[int]] = None

    for shard_idx, src_shard_name in enumerate(sorted_shards, start=1):
        out_shard_name = f"model-{shard_idx:05d}-of-{total_out_shards:05d}.safetensors"
        src_shard_path = raw_dir / src_shard_name
        out_shard_path = out_dir / out_shard_name

        # Count dropped params cleanly too for reporting
        out_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(src_shard_path), framework="pt", device="cpu") as f:
            for full_k in f.keys():
                shape = f.get_slice(full_k).get_shape()
                numel = 1
                for dim in shape:
                    numel *= dim
                orig_param_count += numel

            for full_k in shard_to_keys[src_shard_name]:
                new_k = full_k.replace("model.language_model.", "model.", 1)
                t = f.get_tensor(full_k)
                if new_k == "model.embed_tokens.weight":
                    orig_embed_shape = list(t.shape)
                    sliced = t.index_select(0, keep_idx_tensor)
                    if pad_rows > 0:
                        pad = torch.zeros((pad_rows, sliced.shape[1]), dtype=sliced.dtype)
                        sliced = torch.cat([sliced, pad], dim=0)
                    t = sliced.contiguous()
                    pruned_embed_shape = list(t.shape)
                out_tensors[new_k] = t
                new_weight_map[new_k] = out_shard_name
                kept_tensor_count += 1
                kept_param_count += t.numel()
                total_size_bytes += t.numel() * t.element_size()

        print(f"Writing pruned shard {shard_idx}/{total_out_shards}: {out_shard_name} ({len(out_tensors)} tensors)")
        save_file(out_tensors, str(out_shard_path), metadata={"format": "pt"})
        del out_tensors
        gc.collect()

    out_index = {
        "metadata": {"total_size": total_size_bytes},
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(out_index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "orig_params": orig_param_count,
        "kept_params": kept_param_count,
        "kept_tensors": kept_tensor_count,
        "dropped_tensor_counts": dict(dropped_counts),
        "total_size_bytes": total_size_bytes,
        "orig_embed_shape": orig_embed_shape,
        "pruned_embed_shape": pruned_embed_shape,
    }


def verify_pruned_artifacts(out_dir: Path, tools_file: Path) -> Dict[str, Any]:
    """Verify AutoConfig + AutoTokenizer load cleanly and XML chat template works."""
    from transformers import AutoConfig, AutoTokenizer

    cfg = AutoConfig.from_pretrained(str(out_dir))
    tok = AutoTokenizer.from_pretrained(str(out_dir))

    tools_data = json.loads(tools_file.read_text(encoding="utf-8"))
    tools = tools_data["openai_tools"]
    sys_prompt = tools_data["system_prompt"]

    rendered = tok.apply_chat_template(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "আসলাম আজ ৫০০ টি লাল ডিম ১০ টাকা করে নিয়েছে"},
        ],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if "<tool_call>" not in rendered and "# Tools" not in rendered:
        raise AssertionError("Chat template did not render tool declarations!")
    if "<think>\n\n</think>" not in rendered:
        raise AssertionError("enable_thinking=False marker missing from rendered template!")

    enc_ids = tok.encode(rendered, add_special_tokens=False)
    if any(i >= cfg.vocab_size for i in enc_ids):
        raise AssertionError(f"Encoded token id exceeded config vocab_size={cfg.vocab_size}")

    return {
        "loaded_config_class": type(cfg).__name__,
        "loaded_model_type": cfg.model_type,
        "loaded_vocab_size": cfg.vocab_size,
        "loaded_tokenizer_class": type(tok).__name__,
        "loaded_tok_len": len(tok),
        "sample_rendered_tokens": len(enc_ids),
    }


def main() -> int:
    load_hf_env()

    parser = argparse.ArgumentParser(description="Prune Qwen3.5-4B to text-only Bengali/English causal LM")
    parser.add_argument("--source", default="unsloth/Qwen3.5-4B", help="Source HF model ID or local path")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/qwen35_prune_work/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/qwen35_prune_work/pruned"))
    parser.add_argument(
        "--dataset-files",
        nargs="+",
        type=Path,
        default=[
            WORKSPACE_ROOT / "dataset" / "train.jsonl",
            WORKSPACE_ROOT / "dataset" / "val.jsonl",
            WORKSPACE_ROOT / "dataset" / "test_eval.jsonl",
        ],
    )
    parser.add_argument("--tools-file", type=Path, default=WORKSPACE_ROOT / "schemas" / "slm_tools.json")
    parser.add_argument("--align-multiple", type=int, default=128)
    parser.add_argument("--push-to-hub", default=None, help="Optional HF repo ID to upload pruned model")
    parser.add_argument("--public", action="store_true", help="Make pushed HF repo public instead of private")
    parser.add_argument("--report-out", type=Path, default=WORKSPACE_ROOT / "schemas" / "prune_report.json")
    args = parser.parse_args()

    t0 = time.time()
    from huggingface_hub import HfApi, snapshot_download

    hf_token = os.environ.get("HF_TOKEN")

    if Path(args.source).is_dir():
        raw_dir = Path(args.source)
    else:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading source model metadata & weights from {args.source} ...")
        snapshot_download(
            repo_id=args.source,
            local_dir=str(args.work_dir),
            token=hf_token,
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "added_tokens.json",
                "special_tokens_map.json",
                "chat_template.jinja",
                "vocab.json",
                "merges.txt",
                "model.safetensors.index.json",
                "*.safetensors",
                "LICENSE",
            ],
        )
        raw_dir = args.work_dir

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    corpus_texts = list(iter_corpus_texts(args.dataset_files, args.tools_file))
    print(f"Collected {len(corpus_texts)} corpus/schema strings for lossless token retention.")

    keep_old_ids, old_to_new, new_vocab_size, tok_stats = prune_tokenizer(
        raw_dir=raw_dir,
        out_dir=args.out_dir,
        corpus_texts=corpus_texts,
        align_multiple=args.align_multiple,
    )
    print(
        f"Pruned tokenizer: {tok_stats['orig_bpe_vocab']} -> {tok_stats['kept_bpe_vocab']} BPE tokens "
        f"(padded vocab_size={new_vocab_size}), round-trip checked on {tok_stats['roundtrip_verified_strings']} strings."
    )

    text_cfg = build_text_only_config(
        raw_config_path=raw_dir / "config.json",
        out_config_path=args.out_dir / "config.json",
        old_to_new=old_to_new,
        new_vocab_size=new_vocab_size,
    )

    weight_stats = prune_safetensor_shards(
        raw_dir=raw_dir,
        out_dir=args.out_dir,
        keep_old_ids=keep_old_ids,
        new_vocab_size=new_vocab_size,
    )

    for aux in ("LICENSE",):
        src_aux = raw_dir / aux
        if src_aux.is_file():
            shutil.copy2(src_aux, args.out_dir / aux)

    verify_stats = verify_pruned_artifacts(args.out_dir, args.tools_file)

    orig_mb = round(weight_stats["orig_params"] * 2 / (1024 * 1024), 2)
    disk_bytes = sum(p.stat().st_size for p in args.out_dir.rglob("*") if p.is_file())
    disk_mb = round(disk_bytes / (1024 * 1024), 2)

    report = {
        "source_model": args.source,
        "architecture": text_cfg["architectures"],
        "model_type": text_cfg["model_type"],
        "elapsed_sec": round(time.time() - t0, 1),
        "tokenizer": tok_stats,
        "weights": weight_stats,
        "verification": verify_stats,
        "pruned_dir_disk_bytes": disk_bytes,
        "pruned_dir_disk_mb": disk_mb,
        "approx_orig_bf16_mb": orig_mb,
    }

    report_json = json.dumps(report, ensure_ascii=False, indent=2)
    (args.out_dir / "prune_report.json").write_text(report_json, encoding="utf-8")
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(report_json, encoding="utf-8")

    # Write clean README model card (HF requires a valid hub model id for base_model YAML)
    base_id = args.source if not Path(args.source).is_dir() else "unsloth/Qwen3.5-4B"
    card = (
        f"---\nbase_model: {base_id}\nlibrary_name: transformers\ntags:\n"
        f"- qwen3_5_text\n- bengali\n- pruned\n---\n\n"
        f"# Pruned Text-Only Bengali/English Base ({base_id})\n\n"
        f"- Architecture: `{text_cfg['architectures'][0]}` (`{text_cfg['model_type']}`)\n"
        f"- Dropped tensors: {weight_stats['dropped_tensor_counts']}\n"
        f"- Kept tensors: {weight_stats['kept_tensors']}\n"
        f"- Parameters: `{weight_stats['orig_params']:,}` -> `{weight_stats['kept_params']:,}`\n"
        f"- Vocab size: `{tok_stats['orig_bpe_vocab']}` -> `{tok_stats['kept_bpe_vocab']}` "
        f"(+`{tok_stats['kept_added_tokens']}` special, padded to `{new_vocab_size}`)\n"
        f"- Verified lossless round-trip on `{tok_stats['roundtrip_verified_strings']}` corpus/schema strings.\n"
    )
    (args.out_dir / "README.md").write_text(card, encoding="utf-8")

    if args.push_to_hub:
        if not hf_token:
            raise RuntimeError("HF_TOKEN not set; cannot push pruned base model to Hugging Face Hub.")
        api = HfApi(token=hf_token)
        api.create_repo(
            repo_id=args.push_to_hub,
            repo_type="model",
            private=not args.public,
            exist_ok=True,
        )
        print(f"Uploading pruned base model to https://huggingface.co/{args.push_to_hub} ...")
        api.upload_folder(
            folder_path=str(args.out_dir),
            repo_id=args.push_to_hub,
            repo_type="model",
            commit_message=(
                f"Upload pruned text-only Bengali/English base "
                f"({weight_stats['orig_params']:,} -> {weight_stats['kept_params']:,} params)"
            ),
        )
        print("Push complete!")

    print(report_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
