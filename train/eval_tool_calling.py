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
import re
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
        return " ".join(val.translate(bn).strip().split())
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


def main() -> int:
    load_hf_env()

    parser = argparse.ArgumentParser(description="Evaluate Qwen3.5-4B MCP tool calling on test_eval.jsonl")
    parser.add_argument("--model-path", default=str(WORKSPACE_ROOT / "outputs" / "qwen35_4b_egg" / "final_lora"))
    parser.add_argument("--test-file", type=Path, default=WORKSPACE_ROOT / "dataset" / "test_eval.jsonl")
    parser.add_argument("--tools-file", type=Path, default=WORKSPACE_ROOT / "schemas" / "slm_tools.json")
    parser.add_argument("--out-report", type=Path, default=WORKSPACE_ROOT / "outputs" / "eval_report.json")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on examples for fast checks")
    parser.add_argument("--max-seq-len", type=int, default=6144)
    args = parser.parse_args()

    from unsloth import FastLanguageModel
    import torch

    hf_token = os.environ.get("HF_TOKEN")
    bundle = json.loads(args.tools_file.read_text(encoding="utf-8"))
    openai_tools = bundle["openai_tools"]
    rows = [json.loads(ln) for ln in args.test_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
        token=hf_token,
    )
    FastLanguageModel.for_inference(model)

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

    for rec in rows:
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

    summary = {
        "model_path": args.model_path,
        "total": stats["total"],
        "tool_name_accuracy": round(stats["tool_name_correct"] / max(1, stats["tool_examples"]), 4),
        "tool_args_accuracy": round(stats["tool_args_exact"] / max(1, stats["tool_examples"]), 4),
        "restraint_accuracy": round(stats["restraint_correct"] / max(1, stats["restraint_examples"]), 4),
        "non_think_accuracy": round(stats["non_think_correct"] / max(1, stats["non_think_total"]), 4),
        "think_accuracy": round(stats["think_correct"] / max(1, stats["think_total"]), 4),
        "details": stats,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
