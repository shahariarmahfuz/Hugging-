#!/usr/bin/env python3
"""Validate train/val/test JSONL datasets against live next_egg Pydantic MCP schemas."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKEND_DIR = Path("/root/next_egg_workspace/next_egg/backend")
DEFAULT_DATASET_DIR = WORKSPACE_ROOT / "dataset"
DEFAULT_SCHEMAS = WORKSPACE_ROOT / "schemas" / "slm_tools.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate MCP dataset against live Pydantic tool schemas")
    parser.add_argument("--backend-dir", type=Path, default=DEFAULT_BACKEND_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--schemas", type=Path, default=DEFAULT_SCHEMAS)
    args = parser.parse_args()

    os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    backend_str = str(args.backend_dir.resolve())
    if backend_str not in sys.path:
        sys.path.insert(0, backend_str)

    from pydantic import ValidationError
    from app.mcp.tools import MCP_TOOL_MAP

    bundle = json.loads(args.schemas.read_text(encoding="utf-8"))
    allowed_tool_names = {t["name"] for t in bundle["mcp_tools"]}
    assert len(allowed_tool_names) == 16, f"Expected 16 tools, got {len(allowed_tool_names)}"

    split_files = [
        ("train", args.dataset_dir / "train.jsonl"),
        ("val", args.dataset_dir / "val.jsonl"),
        ("test_eval", args.dataset_dir / "test_eval.jsonl"),
    ]

    all_errors: List[str] = []
    prompts_by_split: Dict[str, set[str]] = {}
    tool_counts_all: Counter[str] = Counter()

    for split_name, path in split_files:
        if not path.is_file():
            all_errors.append(f"Missing dataset file: {path}")
            continue

        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        split_prompts: set[str] = set()
        split_tool_counts: Counter[str] = Counter()
        think_count = 0
        restraint_count = 0

        for line_no, ln in enumerate(lines, 1):
            rec = json.loads(ln)
            msgs = rec.get("messages") or []
            if len(msgs) < 3 or msgs[0].get("role") != "system" or msgs[1].get("role") != "user":
                all_errors.append(f"{split_name}:{line_no} malformed leading roles")
                continue

            if rec.get("enable_thinking"):
                think_count += 1

            first_prompt = msgs[1]["content"].strip()
            split_prompts.add(first_prompt)

            has_tool_call = False
            pending_tool_names: List[str] = []
            for m_idx, msg in enumerate(msgs):
                role = msg.get("role")
                if role == "assistant":
                    tcs = msg.get("tool_calls") or []
                    if tcs:
                        has_tool_call = True
                    for tc in tcs:
                        fn = tc.get("function") or {}
                        tname = fn.get("name")
                        targs = fn.get("arguments")
                        if tname not in allowed_tool_names:
                            all_errors.append(f"{split_name}:{line_no} unknown/non-SLM tool '{tname}'")
                            continue
                        if isinstance(targs, str):
                            try:
                                targs = json.loads(targs)
                            except Exception as exc:
                                all_errors.append(f"{split_name}:{line_no} invalid JSON args on '{tname}': {exc}")
                                continue
                        tool_def = MCP_TOOL_MAP[tname]
                        try:
                            tool_def.args_model.model_validate(targs or {})
                        except ValidationError as exc:
                            all_errors.append(f"{split_name}:{line_no} Pydantic validation failed for '{tname}': {exc}")
                        split_tool_counts[tname] += 1
                        tool_counts_all[tname] += 1
                        pending_tool_names.append(tname)
                elif role == "tool":
                    if not pending_tool_names:
                        all_errors.append(f"{split_name}:{line_no} unexpected tool message at index {m_idx}")
                    else:
                        pending_tool_names.pop(0)
            if not has_tool_call:
                restraint_count += 1
            if msgs[-1].get("role") != "assistant" or not (msgs[-1].get("content") or "").strip():
                all_errors.append(f"{split_name}:{line_no} final message must be non-empty assistant text")

        prompts_by_split[split_name] = split_prompts
        missing_in_split = sorted(allowed_tool_names - set(split_tool_counts.keys()))
        print(
            f"[{split_name}] rows={len(lines)} think={think_count} non_think={len(lines)-think_count} "
            f"restraint={restraint_count} tools_covered={len(split_tool_counts)}/16"
        )
        if missing_in_split:
            all_errors.append(f"{split_name} missing tools: {missing_in_split}")

    # Split leakage check
    for a, b in [("train", "val"), ("train", "test_eval"), ("val", "test_eval")]:
        overlap = prompts_by_split.get(a, set()) & prompts_by_split.get(b, set())
        if overlap:
            all_errors.append(f"Prompt overlap between {a} and {b}: {len(overlap)} items")

    print("\nTool distribution across all splits:")
    for tname in sorted(allowed_tool_names):
        print(f"  - {tname:32} {tool_counts_all[tname]}")

    if all_errors:
        print(f"\nVALIDATION FAILED ({len(all_errors)} errors):", file=sys.stderr)
        for err in all_errors[:25]:
            print("  *", err, file=sys.stderr)
        return 1

    print("\nVALIDATION PASSED: 0 errors, 100% Pydantic compliance, 16/16 tools covered across all splits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
