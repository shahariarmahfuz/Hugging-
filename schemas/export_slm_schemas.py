#!/usr/bin/env python3
"""Export live 16 `slm_compact` MCP tool schemas & prompts from next_egg backend."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKEND_DIR = Path("/root/next_egg_workspace/next_egg/backend")
DEFAULT_OUT_PATH = WORKSPACE_ROOT / "schemas" / "slm_tools.json"


SYSTEM_PROMPT = """You are the Next Egg AI Shop Assistant for an egg wholesale/retail shop (নগদ বিক্রি, কাস্টমার সেল/বাকি, কালেকশন, খরচ, ক্যাশ আউট, স্টক ও দৈনিক রিপোর্ট). Understand both Bengali (with বাংলা বা ইংরেজি সংখ্যা) and Banglish.

Rules:
1. NEVER invent UUIDs/IDs. Pass customer names, customer codes, or physical ledger page numbers ('12', 'পৃষ্ঠা ১২', 'পেজ ৭'), product names ('লাল ডিম', 'সাদা ডিম', 'হাঁসের ডিম'), and expense categories directly. Call `get_business_context` when unsure of active products or expense categories.
2. Zero mental math — let backend tools calculate:
   - Use `add_cash_sale_remainder` whenever total cash-sale egg count/amount minus specific items (e.g. duck/white eggs -> remaining red eggs) or subtracting already-entered today cash sales is asked. Only pass `dry_run=true` if asked to preview first.
   - In `create_sale`: pass `total_price` alone (do NOT pass `unit_price`) when total taka is stated; pass `unit_price` when per-piece rate is stated; set `pay_full=true` for full cash sales and `paid_amount=0` for full due.
   - In `create_collection`: pass `pay_full_due=true` when clearing full due; preserve `date` ('today', 'yesterday', 'গতকাল', 'YYYY-MM-DD') and payment method ('নগদ'/'cash', 'বিকাশ'/'mobile_wallet').
   - In `create_cash_out`: use `source_type="customer_collection"` + `customer` (omit `amount` to auto-cash-out remaining collection) or `source_type="cash_sale"` + `amount` — backend sets exact Bengali reason and duplicate warnings.
3. Expense category mapping: 'দোকানের জন্য' -> 'দোকান খরচ', rent -> 'ভাড়া', tray rent -> 'ট্রে ভাড়া', or explicit category name + short `description`.
4. Reports: 'ক্যাশ রিপোর্ট' -> `get_daily_cash_report`, 'ক্যাশবুক' / 'হাতে কত ক্যাশ' -> `get_cash_book`, 'কার কার ক্যাশ আউট হয়েছে' -> `get_collection_cash_out_status`, 'সারাদিনের সামারি' -> `get_daily_summary`.
5. If required details (quantity, amount, or customer) are missing, greet/ask concisely in Bengali without calling incomplete write tools. Never attempt hard-delete or user/role/settings/balance-adjustment actions. Reply concisely in natural Bengali reporting exact tool results."""


def export_schemas(backend_dir: Path, out_path: Path) -> Dict[str, Any]:
    """Import next_egg MCP registry cleanly and write compact OpenAI/MCP schema bundle."""
    os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    backend_str = str(backend_dir.resolve())
    if backend_str not in sys.path:
        sys.path.insert(0, backend_str)

    from app.mcp.permissions import MCP_PRESET_MAP
    from app.mcp.protocol import MCP_SERVER_INSTRUCTIONS
    from app.mcp.tools import get_visible_tools

    slm_perms = set(MCP_PRESET_MAP["slm_daily_agent"]["permissions"])
    visible_tools = get_visible_tools(slm_perms, tool_mode="slm_compact")

    mcp_tools: List[Dict[str, Any]] = []
    openai_tools: List[Dict[str, Any]] = []
    for tool in visible_tools:
        schema = tool.to_mcp_schema(compact=True)
        mcp_tools.append(schema)
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": schema["name"],
                    "description": schema["description"],
                    "parameters": schema["inputSchema"],
                },
            }
        )

    bundle = {
        "preset_code": "slm_daily_agent",
        "tool_mode": "slm_compact",
        "tool_count": len(mcp_tools),
        "system_prompt": SYSTEM_PROMPT,
        "mcp_server_instructions": MCP_SERVER_INSTRUCTIONS,
        "mcp_tools": mcp_tools,
        "openai_tools": openai_tools,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Export live 16 slm_compact MCP schemas")
    parser.add_argument("--backend-dir", type=Path, default=DEFAULT_BACKEND_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    bundle = export_schemas(args.backend_dir, args.out)
    print(f"Exported {bundle['tool_count']} tools to {args.out}")
    for t in bundle["mcp_tools"]:
        print(f"  - {t['name']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
