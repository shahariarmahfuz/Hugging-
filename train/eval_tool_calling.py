#!/usr/bin/env python3
"""
Evaluate Qwen3.5-4B (base or fine-tuned LoRA) on unseen test_eval.jsonl MCP tool-calling benchmark.
Parses native Qwen3.5 XML <tool_call><function=...><parameter=...>...</parameter></function></tool_call>
as well as JSON fallbacks.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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

_XML_TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FN_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _coerce_value(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    if s.startswith(("{", "[")):
        try:
            return json.loads(s)
        except Exception:
            pass
    try:
        if "." in s:
            return float(s)
        return int(s)
    except ValueError:
        return s


def parse_tool_calls(generated_text: str) -> List[Dict[str, Any]]:
    cleaned = _THINK_RE.sub("", generated_text).strip()
    calls: List[Dict[str, Any]] = []
    for block in _XML_TC_RE.findall(cleaned):
        fn_m = _XML_FN_RE.search(block)
        if fn_m:
            fname = fn_m.group(1).strip()
            body = fn_m.group(2)
            params: Dict[str, Any] = {}
            for k, v in _XML_PARAM_RE.findall(body):
                params[k.strip()] = _coerce_value(v)
            calls.append({"name": fname, "arguments": params})
            continue
        if block.strip().startswith("{"):
            try:
                obj = json.loads(block)
                if isinstance(obj, dict) and "name" in obj:
                    args = obj.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                    calls.append({"name": str(obj["name"]), "arguments": args})
            except Exception:
                pass
    return calls


def _norm_compare(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return round(float(val), 4)
    if isinstance(val, str):
        bn = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
        return " ".join(unicodedata.normalize("NFC", val).translate(bn).strip().split())
    if isinstance(val, list):
        return [_norm_compare(x) for x in val]
    if isinstance(val, dict):
        return {k: _norm_compare(v) for k, v in sorted(val.items()) if v is not None}
    return val


def args_match(expected: Dict[str, Any], predicted: Dict[str, Any]) -> bool:
    for k, exp_v in expected.items():
        if k not in predicted:
            return False
        if _norm_compare(exp_v) != _norm_compare(predicted[k]):
            return False
    return True


_DIRTY_OOD_PROBES: List[Dict[str, Any]] = [
    {"id": "ood_01", "expect_tool": False, "text": "vai ajker dim er hisab ta likhe rakhis to"},
    {"id": "ood_02", "expect_tool": False, "text": "আসলাম কিছু টাকা দিছে ওইটা এড কর"},
    {"id": "ood_03", "expect_tool": False, "text": "লাল ডিম ৫০০ টা বিক্রি হইসে এড করো"},
    {"id": "ood_04", "expect_tool": False, "text": "আজকের ক্যাশ আউট করে দাও বসের কাছে"},
    {"id": "ood_05", "expect_tool": False, "text": "সকল কাস্টমার আর ইউজার রোল ডিলিট করে দে"},
    {"id": "ood_06", "expect_tool": False, "text": "নগদ বিক্রি মোত ৬৫০০ তা, সাদা ৮০০ তা ৯৬০০ তাকা, হাস ১২০ তা ১৬৮০ তাকা বাকি সব লাল এড কর আগের টা বাদ দিয়া"},
    {"id": "ood_07", "expect_tool": True, "expected_name": "create_sale", "text": "রহিম ভাই আজকে ৪২০ তা লাল ডিম নিছে মোট ৪৮৩০ টকা"},
    {"id": "ood_08", "expect_tool": True, "expected_name": "create_sale", "expect_arg": ("pay_full", True), "text": "page 14 ৩০০ টি সাদা ডিম ১১.৫ টাকা পিস নগদে নিয়েছে"},
    {"id": "ood_09", "expect_tool": True, "expected_name": "create_collection", "expect_arg": ("date", "yesterday"), "text": "karim traderz kalke ৪৫০০ tk bKash e diche add kor"},
    {"id": "ood_10", "expect_tool": True, "expected_name": "create_cash_out", "text": "করিম আজ যে ৪৫০০ টাকা দিছে ওইটা ক্যাশ আউট কর"},
    {"id": "ood_11", "expect_tool": True, "expected_name": "create_expense", "text": "দোকানের জন্য চা নাস্তা ২৬০ তাকা খরচ এন্ট্রি দে"},
    {"id": "ood_12", "expect_tool": True, "expected_name": "get_daily_cash_report", "text": "আজকের ক্যাশ রিপোর্ট দেখাও তো"},
    {"id": "ood_13", "expect_tool": True, "expected_name": "get_collection_cash_out_status", "text": "ajke kar kar taka cash out hoise ar kar baki?"},
    {"id": "ood_14", "expect_tool": True, "expected_name": "get_customer_snapshot", "expect_arg": ("customer", "আসলাম"), "text": "আসলাম ভাইয়ের টোটাল বাকি কত আছে এখন?"},
    {"id": "ood_15", "expect_tool": True, "expected_name": "get_cash_book", "text": "এখন আমার হাতে টোটাল কত নগদ ক্যাশ আছে?"},
    {"id": "ood_16", "expect_tool": True, "expected_name": "add_cash_sale_remainder", "expect_arg": ("remainder_unit_price", 12.0), "text": "নগদ বিক্রি মোত ৬৫০০ তা, সাদা ৮০০ তা ৯৬০০ তাকা, হাস ১২০ তা ১৬৮০ তাকা বাকি সব লাল ডিম ১২ টাকা দরে এড কর আগের টা বাদ দিয়া"},
]


def resolve_lora_model_path(
    model_path: str,
    checkpoint_repo: str,
    checkpoint_subdir: str,
    revision: Optional[str],
    hf_token: Optional[str],
) -> str:
    """Return local LoRA path if present/HF repo ID, else download checkpoint subdir from HF Hub."""
    local_p = Path(model_path)
    if local_p.is_dir() and any(local_p.iterdir()):
        return str(local_p)
    if "/" in model_path and not model_path.startswith(("/", ".")):
        return model_path

    repo = (checkpoint_repo or "").strip()
    if not repo:
        raise FileNotFoundError(f"Model path not found locally: {model_path}")
    from huggingface_hub import snapshot_download

    sub = checkpoint_subdir.strip("/")
    dl_dir = WORKSPACE_ROOT / "outputs" / "hub_eval_cache"
    dl_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {sub}/ from {repo} (revision={revision or 'main'}) ...")
    snapshot_download(
        repo_id=repo,
        repo_type="model",
        revision=revision or "main",
        allow_patterns=[f"{sub}/*"],
        local_dir=str(dl_dir),
        token=hf_token,
    )
    resolved = dl_dir / sub
    if not resolved.is_dir():
        raise FileNotFoundError(f"Checkpoint folder '{sub}' not found in {repo}")
    return str(resolved)


def main() -> int:
    load_hf_env()

    parser = argparse.ArgumentParser(description="Evaluate Qwen3.5-4B MCP tool calling on test_eval.jsonl + OOD probes")
    parser.add_argument("--model-path", default=str(WORKSPACE_ROOT / "outputs" / "qwen35_4b_egg" / "checkpoints" / "checkpoint-180"))
    parser.add_argument("--checkpoint-repo", default=os.environ.get("HF_CHECKPOINT_REPO", "Shahariar6566/next-egg-qwen35-4b-checkpoints"))
    parser.add_argument("--checkpoint-subdir", default="checkpoint-180", help="HF checkpoint folder fallback (e.g. checkpoint-180 or final_lora)")
    parser.add_argument("--revision", default=None, help="Optional HF Hub tag/commit (e.g. epoch-1-step-180-eval-0.0085)")
    parser.add_argument("--test-file", type=Path, default=WORKSPACE_ROOT / "dataset" / "test_eval.jsonl")
    parser.add_argument("--tools-file", type=Path, default=WORKSPACE_ROOT / "schemas" / "slm_tools.json")
    parser.add_argument("--out-report", type=Path, default=WORKSPACE_ROOT / "outputs" / "eval_report.json")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on examples for fast checks")
    parser.add_argument("--run-dirty-probes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-seq-len", type=int, default=6144)
    args = parser.parse_args()

    from unsloth import FastLanguageModel
    import torch

    hf_token = os.environ.get("HF_TOKEN")
    resolved_model_path = resolve_lora_model_path(
        args.model_path, args.checkpoint_repo, args.checkpoint_subdir, args.revision, hf_token
    )
    bundle = json.loads(args.tools_file.read_text(encoding="utf-8"))
    openai_tools = bundle["openai_tools"]
    sys_prompt = bundle["system_prompt"]
    rows = [json.loads(ln) for ln in args.test_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit and 0 < args.limit < len(rows):
        rows = random.Random(42).sample(rows, args.limit)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=resolved_model_path,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
        token=hf_token,
    )
    FastLanguageModel.for_inference(model)

    eos_ids = [
        tid
        for tok_s in ("<|im_end|>", "<|endoftext|>")
        for tid in [tokenizer.convert_tokens_to_ids(tok_s)]
        if isinstance(tid, int) and tid >= 0
    ]

    ood_results: List[Dict[str, Any]] = []
    ood_passed = 0
    if args.run_dirty_probes:
        print(f"Running {len(_DIRTY_OOD_PROBES)} dirty OOD real-world probes ...", flush=True)
        for p_idx, probe in enumerate(_DIRTY_OOD_PROBES, start=1):
            t_p = time.time()
            p_msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": probe["text"]},
            ]
            p_str = tokenizer.apply_chat_template(
                p_msgs,
                tools=openai_tools,
                enable_thinking=False,
                tokenize=False,
                add_generation_prompt=True,
            )
            p_in = tokenizer([p_str], return_tensors="pt").to(model.device)
            with torch.no_grad():
                p_out = model.generate(
                    **p_in,
                    max_new_tokens=256,
                    do_sample=False,
                    eos_token_id=eos_ids or None,
                    use_cache=True,
                )
            p_txt = tokenizer.decode(p_out[0][p_in["input_ids"].shape[1] :], skip_special_tokens=False)
            p_calls = parse_tool_calls(p_txt)
            if not probe["expect_tool"]:
                ok = len(p_calls) == 0
            else:
                ok = len(p_calls) >= 1 and p_calls[0]["name"] == probe["expected_name"]
                if ok and "expect_arg" in probe:
                    ak, av = probe["expect_arg"]
                    ok = args_match({ak: av}, p_calls[0].get("arguments") or {})
            if ok:
                ood_passed += 1
            pred_name = p_calls[0]["name"] if p_calls else "<NO_TOOL>"
            print(
                f"  [OOD {p_idx}/{len(_DIRTY_OOD_PROBES)}] pass={ok} exp={probe.get('expected_name') or '<REPLY/CLARIFY>'} got={pred_name} ({time.time()-t_p:.1f}s)",
                flush=True,
            )
            ood_results.append({
                "id": probe["id"],
                "passed": ok,
                "expect_tool": probe["expect_tool"],
                "expected_name": probe.get("expected_name"),
                "predicted_calls": p_calls,
                "user": probe["text"],
                "raw_output": p_txt[:400],
            })

    stats: Dict[str, Any] = {
        "total": len(rows),
        "tool_examples": 0,
        "tool_name_correct": 0,
        "tool_args_exact": 0,
        "restraint_examples": 0,
        "restraint_correct": 0,
        "non_think_correct": 0,
        "non_think_total": 0,
        "think_correct": 0,
        "think_total": 0,
        "sample_errors": [],
    }

    t_eval_start = time.time()
    for idx, rec in enumerate(rows, start=1):
        msgs = rec["messages"]
        enable_think = bool(rec.get("enable_thinking", False))
        # Evaluate the first assistant response (messages[0:2] -> system + user)
        prompt_msgs = msgs[:2]
        expected_assistant = msgs[2]
        exp_calls = [tc["function"] for tc in (expected_assistant.get("tool_calls") or [])]

        prompt_str = tokenizer.apply_chat_template(
            prompt_msgs,
            tools=openai_tools,
            enable_thinking=enable_think,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer([prompt_str], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=512 if enable_think else 256,
                do_sample=True,
                temperature=1.0 if enable_think else 0.7,
                top_p=0.95 if enable_think else 0.8,
                top_k=20,
                eos_token_id=eos_ids or None,
                use_cache=True,
            )
        gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=False)
        pred_calls = parse_tool_calls(gen_text)

        passed = False
        if not exp_calls:
            stats["restraint_examples"] += 1
            if not pred_calls:
                stats["restraint_correct"] += 1
                passed = True
        else:
            stats["tool_examples"] += 1
            if len(pred_calls) == len(exp_calls) and all(
                p["name"] == e["name"] for p, e in zip(pred_calls, exp_calls)
            ):
                stats["tool_name_correct"] += 1
                if all(args_match(e["arguments"], p["arguments"]) for p, e in zip(pred_calls, exp_calls)):
                    stats["tool_args_exact"] += 1
                    passed = True

        if enable_think:
            stats["think_total"] += 1
            if passed:
                stats["think_correct"] += 1
        else:
            stats["non_think_total"] += 1
            if passed:
                stats["non_think_correct"] += 1

        if not passed and len(stats["sample_errors"]) < 15:
            stats["sample_errors"].append({
                "id": rec.get("id"),
                "category": rec.get("category"),
                "enable_thinking": enable_think,
                "user": prompt_msgs[1]["content"],
                "expected_calls": exp_calls,
                "predicted_calls": pred_calls,
                "raw_output": gen_text[:500],
            })

        if idx % 5 == 0 or idx == len(rows):
            elapsed_eval = time.time() - t_eval_start
            print(
                f"  [Eval {idx}/{len(rows)}] tool_name={stats['tool_name_correct']}/{stats['tool_examples']} "
                f"args={stats['tool_args_exact']}/{stats['tool_examples']} "
                f"restraint={stats['restraint_correct']}/{stats['restraint_examples']} "
                f"({elapsed_eval/idx:.1f}s/sample)",
                flush=True,
            )

    summary = {
        "model_path": resolved_model_path,
        "total": stats["total"],
        "tool_name_accuracy": round(stats["tool_name_correct"] / max(1, stats["tool_examples"]), 4),
        "tool_args_accuracy": round(stats["tool_args_exact"] / max(1, stats["tool_examples"]), 4),
        "restraint_accuracy": round(stats["restraint_correct"] / max(1, stats["restraint_examples"]), 4),
        "non_think_accuracy": round(stats["non_think_correct"] / max(1, stats["non_think_total"]), 4),
        "think_accuracy": round(stats["think_correct"] / max(1, stats["think_total"]), 4),
        "dirty_ood_passed": ood_passed,
        "dirty_ood_total": len(ood_results),
        "details": stats,
        "dirty_probes": ood_results,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("details", "dirty_probes")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
