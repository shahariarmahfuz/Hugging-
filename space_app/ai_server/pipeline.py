"""ReAct multi-step tool loop and full chat execution pipeline."""

import copy
import difflib
import json
import re
import secrets
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException

from .config import CATALOG_MUTATING_TOOLS, MAX_BATCH_TASKS, MAX_REACT_STEPS, SLM_OPENAI_TOOLS, WRITE_TOOLS
from .formatter import (
    _compact_tool_result,
    _fmt_money,
    _format_line_items_summary,
    _to_float_or_none,
    format_mcp_result_bn,
    parse_model_json_output,
    parse_qwen_tool_calls,
)
from .guards import (
    _annotate_live_entities_for_model,
    _extract_ascii_numbers,
    _guard_entity_call,
    _is_ungrounded_reconcile_query,
    _num_in_set,
    is_explicit_single_cash_out_with_reason,
)
from .mcp_client import (
    build_hisab_system_prompt,
    call_mcp,
    get_live_catalog,
    invalidate_db_cache,
    resolve_target_connection,
)
from .model_engine import _generate_model_turn
from .normalizer import (
    _norm_bn_orth,
    _strip_bn_inflection,
    normalize_args_with_live_db,
    reconcile_collection_cash_out_status,
)
from .reconcile import (
    _execute_reconcile_customer_daily_sales,
    _try_parse_daily_reconcile_request,
)
from .schemas import ChatRequest

_AGENT_TOOL_META: Dict[str, Tuple[str, str, str]] = {
    "plan": ("plan", "কাজের ধাপ সাজানো হচ্ছে...", "ধাপে ধাপে কাজের পরিকল্পনা"),
    "get_daily_cash_report": ("search", "দৈনিক ক্যাশ রিপোর্ট আনা হচ্ছে...", "দৈনিক ক্যাশ রিপোর্ট যাচাই"),
    "get_cash_book": ("search", "ক্যাশবুক যাচাই করা হচ্ছে...", "ক্যাশ ইন হ্যান্ড ও লেজার দেখা"),
    "get_dashboard_summary": ("search", "ড্যাশবোর্ড সারাংশ আনা হচ্ছে...", "ড্যাশবোর্ড সারাংশ দেখা"),
    "list_sales": ("search", "বিক্রির তালিকা খোঁজা হচ্ছে...", "বিক্রির ইনভয়েস যাচাই"),
    "list_purchases": ("search", "ক্রয়ের তালিকা খোঁজা হচ্ছে...", "ক্রয়ের ইনভয়েস যাচাই"),
    "list_collections": ("search", "কালেকশন তালিকা খোঁজা হচ্ছে...", "কালেকশন তালিকা যাচাই"),
    "list_expense_categories": ("search", "খরচের ক্যাটাগরি যাচাই হচ্ছে...", "খরচের ক্যাটাগরি দেখা"),
    "list_expenses": ("search", "খরচের তালিকা খোঁজা হচ্ছে...", "খরচের তালিকা যাচাই"),
    "list_cash_outs": ("search", "ক্যাশ আউট তালিকা খোঁজা হচ্ছে...", "ক্যাশ আউট যাচাই"),
    "list_supplier_payments": ("search", "সাপ্লায়ার পেমেন্ট খোঁজা হচ্ছে...", "সাপ্লায়ার পেমেন্ট তালিকা দেখা"),
    "list_farm_payments": ("search", "ফার্ম পেমেন্ট খোঁজা হচ্ছে...", "ফার্ম পেমেন্ট তালিকা দেখা"),
    "list_customers": ("search", "কাস্টমার তালিকা খোঁজা হচ্ছে...", "কাস্টমার তালিকা দেখা"),
    "list_suppliers": ("search", "সাপ্লায়ার তালিকা খোঁজা হচ্ছে...", "সাপ্লায়ার তালিকা দেখা"),
    "list_products": ("verify", "প্রোডাক্ট ও স্টক যাচাই হচ্ছে...", "প্রোডাক্ট ও স্টক তালিকা দেখা"),
    "search_customers": ("search", "কাস্টমার খোঁজা হচ্ছে...", "কাস্টমার সার্চ"),
    "search_suppliers": ("search", "সাপ্লায়ার খোঁজা হচ্ছে...", "সাপ্লায়ার সার্চ"),
    "search_products": ("search", "প্রোডাক্ট খোঁজা হচ্ছে...", "প্রোডাক্ট সার্চ"),
    "get_customer_ledger": ("search", "কাস্টমার খাতা যাচাই হচ্ছে...", "কাস্টমার লেজার ও বাকি দেখা"),
    "get_supplier_ledger": ("search", "সাপ্লায়ার খাতা যাচাই হচ্ছে...", "সাপ্লায়ার লেজার ও বাকি দেখা"),
    "get_daily_stock_report": ("verify", "স্টক রিপোর্ট যাচাই হচ্ছে...", "দৈনিক ডিমের স্টক রিপোর্ট"),
    "get_stock_summary": ("verify", "স্টক সারাংশ যাচাই হচ্ছে...", "মোট স্টক সারাংশ"),
    "get_due_summary": ("verify", "বাকি হিসাব যাচাই হচ্ছে...", "কাস্টমার বাকি সারাংশ"),
    "get_collection_report": ("verify", "কালেকশন রিপোর্ট যাচাই হচ্ছে...", "কালেকশন রিপোর্ট দেখা"),
    "get_farm_report": ("verify", "ফার্ম রিপোর্ট যাচাই হচ্ছে...", "ফার্ম রিপোর্ট দেখা"),
    "create_sale": ("code", "নতুন বিক্রি সেভ হচ্ছে...", "নতুন বিক্রি এন্ট্রি সেভ"),
    "add_cash_sale_remainder": ("code", "দৈনিক নগদ বিক্রি হিসাব ও সেভ হচ্ছে...", "অবশিষ্ট নগদ বিক্রি এন্ট্রি"),
    "get_business_context": ("search", "তারিখ ও ব্যবসার তথ্য আনা হচ্ছে...", "ব্যবসায়িক প্রসঙ্গ যাচাই"),
    "get_customer_snapshot": ("search", "কাস্টমারের হিসাব ও লেনদেন দেখা হচ্ছে...", "কাস্টমার স্ন্যাপশট ও বাকি"),
    "get_collection_cash_out_status": ("verify", "কালেকশন বনাম ক্যাশ আউট যাচাই হচ্ছে...", "কালেকশন ও ক্যাশ আউট স্ট্যাটাস"),
    "get_daily_summary": ("verify", "দৈনিক সারাংশ আনা হচ্ছে...", "দৈনিক মোট সারসংক্ষেপ"),
    "reconcile_customer_daily_sales": ("code", "সারাদিনের বিক্রি হিসাব মেলানো হচ্ছে...", "দৈনিক বিক্রি সমন্বয় ও সেভ"),
    "create_collection": ("code", "কালেকশন এন্ট্রি সেভ হচ্ছে...", "কাস্টমার কালেকশন সেভ"),
    "create_supplier_payment": ("code", "সাপ্লায়ার পেমেন্ট সেভ হচ্ছে...", "সাপ্লায়ার পেমেন্ট সেভ"),
    "create_purchase": ("code", "ক্রয় এন্ট্রি সেভ হচ্ছে...", "সাপ্লায়ার থেকে ক্রয় সেভ"),
    "create_expense": ("code", "খরচ এন্ট্রি সেভ হচ্ছে...", "খরচ এন্ট্রি সেভ"),
    "create_cash_out": ("code", "ক্যাশ আউট সেভ হচ্ছে...", "ক্যাশ আউট এন্ট্রি সেভ"),
    "create_customer": ("code", "নতুন কাস্টমার যুক্ত হচ্ছে...", "নতুন কাস্টমার তৈরি"),
    "create_supplier": ("code", "নতুন সাপ্লায়ার যুক্ত হচ্ছে...", "নতুন সাপ্লায়ার তৈরি"),
    "create_product": ("code", "নতুন প্রোডাক্ট যুক্ত হচ্ছে...", "নতুন প্রোডাক্ট তৈরি"),
    "commit_daily_batch": ("code", "ব্যাচ এন্ট্রি সেভ হচ্ছে...", "দৈনিক ব্যাচ কনফার্ম ও সেভ"),
}


def _describe_agent_step(tname: str, norm_args: Optional[Dict[str, Any]] = None) -> Tuple[str, str, str]:
    """Return (tool_icon_kind, status_banner, clean_bn_label) without exposing raw JSON."""
    icon_kind, banner, label = _AGENT_TOOL_META.get(
        tname,
        (
            "code" if tname.startswith(("create_", "update_", "delete_", "commit_")) else "verify",
            "তথ্য যাচাই করা হচ্ছে...",
            tname.replace("_", " "),
        ),
    )
    args = norm_args if isinstance(norm_args, dict) else {}
    target = (
        args.get("customer")
        or args.get("supplier")
        or args.get("product")
        or args.get("farm")
        or args.get("search")
        or args.get("name")
        or args.get("category")
        or args.get("target_date")
    )
    if target and str(target).strip():
        t_clean = str(target).strip()
        if len(t_clean) > 32:
            t_clean = t_clean[:32] + "…"
        label = f"{label} · {t_clean}"
    return icon_kind, banner, label


def _clean_step_preview(step_summary: str) -> str:
    """Turn a Bengali tool summary into a concise 1-2 line preview for the timeline log (no JSON)."""
    if not step_summary:
        return ""
    lines = []
    for raw_ln in str(step_summary).splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        ln = re.sub(r"^[✅❌⚠️📊📋•\-\s]+", "", ln).strip()
        if ln:
            lines.append(ln)
        if len(lines) >= 2:
            break
    out = "\n".join(lines)
    return out[:220] + ("…" if len(out) > 220 else "")

def _fuzzy_fallback_search(
    tool_name: str,
    query: str,
    mcp_url: str,
    api_key: str,
) -> List[Dict[str, Any]]:
    """Return close catalog candidates when exact SQL ILIKE search_suppliers/search_customers returns 0 rows."""
    q_clean = str(query or "").strip()
    if not q_clean or tool_name not in ("search_suppliers", "search_customers"):
        return []
    key = "suppliers" if tool_name == "search_suppliers" else "customers"
    try:
        items = get_live_catalog(mcp_url, api_key).get(key, [])
    except Exception:
        return []
    if not items:
        return []

    q_orth = _norm_bn_orth(q_clean)
    q_tokens = set()
    for tok in re.findall(r"[\u0980-\u09FFA-Za-z0-9\-]+", q_clean):
        for st in _strip_bn_inflection(tok):
            so = _norm_bn_orth(st)
            if len(so) >= 2:
                q_tokens.add(so)

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for it in items:
        if not isinstance(it, dict) or str(it.get("status") or "active").lower() != "active":
            continue
        nm = str(it.get("name") or "").strip()
        if not nm:
            continue
        nm_orth = _norm_bn_orth(nm)
        nm_tokens = {_norm_bn_orth(t) for t in re.findall(r"[\u0980-\u09FFA-Za-z0-9\-]+", nm) if len(t) >= 2}
        token_hit = any(qt in nm_orth or any(qt in nt or nt in qt for nt in nm_tokens) for qt in q_tokens)
        full_ratio = difflib.SequenceMatcher(None, q_orth, nm_orth).ratio() if (q_orth and nm_orth) else 0.0
        tok_best = 0.0
        for qt in q_tokens:
            for nt in nm_tokens:
                tok_best = max(tok_best, difflib.SequenceMatcher(None, qt, nt).ratio())
        score = max(full_ratio, 0.85 if token_hit else 0.0, tok_best * 0.82)
        if score >= 0.65:
            scored.append((score, it))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [it for _, it in scored[:5]]


_PENDING_APPROVALS: Dict[str, Dict[str, Any]] = {}
_APPROVAL_LOCK = threading.Lock()
_APPROVAL_WAIT_SEC = 300.0


class ApprovalContext:
    """Shared per-request permission gate state (Normal Mode vs Turbo Mode)."""

    def __init__(
        self,
        auto_approve: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        self.auto_approve = bool(auto_approve)
        self.cancel_event = cancel_event or threading.Event()


def resolve_pending_approval(approval_id: str, decision: str) -> bool:
    """Wake a paused write-tool gate with user decision ('approve', 'approve_turn', 'approve_turbo', 'reject')."""
    with _APPROVAL_LOCK:
        entry = _PENDING_APPROVALS.get(approval_id)
        if not entry:
            return False
        entry["decision"] = decision
        entry["event"].set()
        return True


def _format_approval_details(
    tool_name: str,
    args: Dict[str, Any],
    products: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, str, List[str]]:
    """Build clean title, compact summary, and detail chips for the Normal Mode permission card."""
    _icon, _banner, label = _describe_agent_step(tool_name, args)
    chips: List[str] = []
    if args.get("customer"):
        chips.append(f"কাস্টমার: {args['customer']}")
    if args.get("supplier"):
        chips.append(f"সাপ্লায়ার: {args['supplier']}")
    if args.get("category"):
        chips.append(f"ক্যাটাগরি: {args['category']}")
    if args.get("farm"):
        chips.append(f"ফার্ম: {args['farm']}")
    if args.get("amount") is not None:
        chips.append(f"পরিমাণ: {_fmt_money(args.get('amount'), '৳')}")
    if args.get("total_amount") is not None:
        chips.append(f"মোট টাকা: {_fmt_money(args.get('total_amount'), '৳')}")
    if args.get("total_quantity") is not None:
        chips.append(f"মোট পরিমাণ: {args.get('total_quantity')} পিস")
    if args.get("remainder_product"):
        chips.append(f"অবশিষ্ট পণ্য: {args['remainder_product']}")
    if args.get("remainder_unit_price") is not None:
        chips.append(f"দর: {_fmt_money(args.get('remainder_unit_price'), '৳')}")
    if isinstance(args.get("items"), list) and args["items"]:
        parts, est_bill = _format_line_items_summary(
            args["items"], products=products, sym="৳", max_items=4, include_total=True
        )
        if parts:
            chips.append("আইটেম: " + ", ".join(parts))
        if est_bill is not None and est_bill > 0:
            chips.append(f"মোট বিল: {_fmt_money(est_bill, '৳')}")
    if args.get("pay_full"):
        chips.append("পেমেন্ট: সম্পূর্ণ নগদ")
    elif args.get("paid_amount") is not None:
        chips.append(f"নগদ জমা: {_fmt_money(args.get('paid_amount'), '৳')}")
    if args.get("pay_full_due"):
        chips.append("সম্পূর্ণ বকেয়া আদায়")
    if args.get("dry_run"):
        chips.append("ড্রাই-রান (সেভ হবে না)")
    if args.get("refund_amount") is not None:
        chips.append(f"রিফান্ড: {_fmt_money(args.get('refund_amount'), '৳')}")
    if args.get("payment_method"):
        chips.append(f"মাধ্যম: {args['payment_method']}")
    if args.get("reason"):
        chips.append(f"কারণ: {args['reason']}")
    if args.get("description"):
        chips.append(f"বিবরণ: {args['description']}")
    if args.get("name") and not (args.get("customer") or args.get("supplier")):
        chips.append(f"নাম: {args['name']}")
    summary = " · ".join(chips) if chips else _clean_step_preview(json.dumps(args, ensure_ascii=False))
    return label, summary, chips


def _request_tool_approval(
    tool_name: str,
    norm_args: Dict[str, Any],
    emit: Optional[Any],
    approval_ctx: Optional[ApprovalContext],
    step_id: str,
    mcp_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Wait for user permission before mutating writes when running in Normal Mode."""
    if tool_name not in WRITE_TOOLS or approval_ctx is None or approval_ctx.auto_approve:
        return None
    if approval_ctx.cancel_event.is_set():
        return {
            "ok": False,
            "is_error": True,
            "data": {"error_type": "user_cancelled"},
            "error": "রিকোয়েস্টটি ব্যবহারকারী থামিয়েছেন।",
        }
    if emit is None:
        return {
            "ok": False,
            "is_error": True,
            "data": {"error_type": "approval_required_non_stream", "tool": tool_name, "arguments": norm_args},
            "error": f"Normal Mode-এ '{tool_name}' চালানোর আগে পারমিশন প্রয়োজন।",
        }

    approval_id = f"apr_{secrets.token_hex(8)}"
    ev = threading.Event()
    entry: Dict[str, Any] = {"event": ev, "decision": None}
    with _APPROVAL_LOCK:
        _PENDING_APPROVALS[approval_id] = entry

    cat_products = None
    if isinstance(norm_args.get("items"), list) and mcp_url and api_key:
        try:
            cat_products = (get_live_catalog(mcp_url, api_key) or {}).get("products")
        except Exception:
            cat_products = None
    title, summary, chips = _format_approval_details(tool_name, norm_args, products=cat_products)
    emit({
        "type": "approval_required",
        "approval_id": approval_id,
        "step_id": step_id,
        "tool": tool_name,
        "title": title,
        "summary": summary,
        "details": chips,
        "arguments": norm_args,
    })

    decision = "reject"
    try:
        deadline = time.monotonic() + _APPROVAL_WAIT_SEC
        while True:
            if approval_ctx.cancel_event.is_set():
                decision = "cancelled"
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                decision = "timeout"
                break
            if ev.wait(timeout=min(0.5, remaining)):
                decision = str(entry.get("decision") or "reject")
                break
    finally:
        with _APPROVAL_LOCK:
            _PENDING_APPROVALS.pop(approval_id, None)

    approved = decision in ("approve", "approve_turn", "approve_turbo")
    if decision in ("approve_turn", "approve_turbo"):
        approval_ctx.auto_approve = True

    emit({
        "type": "approval_resolved",
        "approval_id": approval_id,
        "step_id": step_id,
        "tool": tool_name,
        "decision": decision,
        "approved": approved,
    })

    if approved:
        return None

    err_msg = (
        "রিকোয়েস্টটি ব্যবহারকারী বাতিল করেছেন।"
        if decision == "cancelled"
        else "পারমিশনের সময়সীমা শেষ হয়েছে — কাজটি চালানো হয়নি।"
        if decision == "timeout"
        else f"ইউজার Normal Mode-এ '{tool_name}' ({title}) চালানোর অনুমতি দেননি। "
             f"এই কাজটি আর না চালিয়ে ইউজারকে বিনয়ীভাবে জানান যে তাঁর সিদ্ধান্তে এটি বাতিল হয়েছে।"
    )
    return {
        "ok": False,
        "is_error": True,
        "data": {"error_type": "user_rejected", "tool": tool_name, "decision": decision},
        "error": err_msg,
    }


def _run_react_sequence(
    base_messages: List[Dict[str, str]],
    sys_prompt: str,
    max_new_tokens: int,
    thinking: bool,
    mcp_url: Optional[str],
    api_key: Optional[str],
    conn_error: Optional[str],
    allow_plan: bool = True,
    emit: Optional[Any] = None,
    step_label_prefix: str = "",
    user_context_text: str = "",
    current_user_text: str = "",
    approval_ctx: Optional[ApprovalContext] = None,
    agent_mode_enabled: bool = True,
) -> Dict[str, Any]:
    """Execute one ReAct loop (up to MAX_REACT_STEPS) or extract top-level `plan` tasks."""
    if not user_context_text:
        user_context_text = "\n".join(
            str(m.get("content") or "")
            for m in base_messages
            if m.get("role") in ("user", "assistant") and not str(m.get("content") or "").startswith("[TOOL_RESULT ")
        )
    if not current_user_text:
        for m in reversed(base_messages):
            if m.get("role") == "user" and not str(m.get("content") or "").startswith("[TOOL_RESULT "):
                current_user_text = str(m.get("content") or "")
                break

    loop_messages: List[Dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        *base_messages,
    ]
    exec_records: List[Dict[str, Any]] = []
    summaries: List[str] = []
    raw_trace: List[str] = []
    seen_calls = set()
    prior_obs_balances: set = set()
    prior_suppliers: List[str] = []
    zero_tool_guard_retries = 0
    plan_guard_retries = 0
    single_plan_retries = 0
    pending_commit_args = None
    total_tokens = 0
    total_elapsed = 0.0
    final_reply_msg: Optional[str] = None
    final_clarify_msg: Optional[str] = None
    parse_error_text: Optional[str] = None
    plan_tasks: List[str] = []

    for step_idx in range(1, MAX_REACT_STEPS + 1):
        if emit is not None:
            lbl = f"⚡ {step_label_prefix}ধাপ {step_idx} চলছে...".strip()
            emit({"type": "step_start", "step": step_idx, "label": lbl})
        try:
            reply_text, n_tok, sec = _generate_model_turn(
                loop_messages,
                max_new_tokens,
                thinking,
                emit=emit,
                step_num=step_idx,
                openai_tools=(SLM_OPENAI_TOOLS if agent_mode_enabled else []),
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

        total_tokens += n_tok
        total_elapsed += sec
        rep_aborted = reply_text.endswith("[REPETITION_ABORTED]")
        if rep_aborted:
            reply_text = reply_text[: -len("[REPETITION_ABORTED]")].strip()
        raw_trace.append(reply_text)

        parsed_qwen = parse_qwen_tool_calls(reply_text)
        calls = parsed_qwen["calls"]
        clean_text = parsed_qwen["clean_text"]
        reasoning_text = parsed_qwen["reasoning"]

        if not calls:
            if rep_aborted:
                final_clarify_msg = (
                    "⚠️ উত্তর তৈরিতে পুনরাবৃত্তি দেখা দেওয়ায় তা তাৎক্ষণিক থামানো হয়েছে — "
                    "অনুগ্রহ করে কাজটি আরেকটু সংক্ষেপে বা নির্দিষ্ট নাম/তারিখসহ লিখুন।"
                )
                break
            if not clean_text:
                parse_error_text = reply_text
                break
            cand_msg = clean_text
            if not exec_records and mcp_url and api_key and not conn_error:
                money_matches = re.findall(
                    r"(?:৳\s*[\d০-৯][,\d০-৯.]*|[\d০-৯][,\d০-৯.]*\s*টাকা)",
                    cand_msg,
                )
                if money_matches:
                    user_nums = _extract_ascii_numbers(current_user_text)
                    fabricated = any(
                        rv > 0 and not _num_in_set(rv, user_nums)
                        for mm in money_matches
                        for rv in _extract_ascii_numbers(mm)
                    )
                    if fabricated:
                        if zero_tool_guard_retries < 1:
                            zero_tool_guard_retries += 1
                            loop_messages.append({
                                "role": "assistant",
                                "content": cand_msg,
                            })
                            loop_messages.append({
                                "role": "user",
                                "content": (
                                    "[SYSTEM_GUARD] কোনো টুল কল না করে টাকার অঙ্ক বা রিপোর্ট বলা নিষিদ্ধ! "
                                    "আগের চ্যাট বা অনুমান থেকে কোনো সংখ্যা বলবেন না। "
                                    "সঠিক লাইভ MCP টুল (যেমন get_daily_summary, get_daily_cash_report, get_cash_book, "
                                    "get_customer_snapshot, list_expenses) কল করে আসল তথ্য আনুন।"
                                ),
                            })
                            continue
                        cand_msg = "দুঃখিত, লাইভ ডাটাবেজ থেকে তথ্য আনা যায়নি — অনুগ্রহ করে নির্দিষ্ট তারিখ বা নাম উল্লেখ করে আবার জিজ্ঞেস করুন।"
            final_reply_msg = cand_msg
            break

        step_tool_calls_meta: List[Dict[str, Any]] = []
        step_tool_responses: List[str] = []
        step_all_terminal_writes = True
        stop_loop = False
        for call in calls:
            tname = call["tool"]
            raw_args = call["arguments"]

            if tname == "plan":
                raw_tasks = raw_args.get("tasks") if isinstance(raw_args, dict) else None
                cleaned_tasks = (
                    [str(t).strip() for t in raw_tasks if str(t).strip()][:MAX_BATCH_TASKS]
                    if isinstance(raw_tasks, list)
                    else []
                )
                if not allow_plan:
                    if single_plan_retries < 1:
                        single_plan_retries += 1
                        loop_messages.append({
                            "role": "assistant",
                            "content": json.dumps({"tool": "plan", "arguments": {"tasks": cleaned_tasks}}, ensure_ascii=False),
                        })
                        loop_messages.append({
                            "role": "user",
                            "content": "[SYSTEM_GUARD] এখানে আবার plan ব্যবহার করা যাবে না — সরাসরি আসল MCP টুল (যেমন list_purchases, list_sales, list_collections, create_collection ইত্যাদি) অথবা clarify/reply কল করুন।",
                        })
                        break
                    parse_error_text = reply_text
                    stop_loop = True
                    break
                if len(cleaned_tasks) < 2:
                    if single_plan_retries < 1:
                        single_plan_retries += 1
                        loop_messages.append({
                            "role": "assistant",
                            "content": json.dumps({"tool": "plan", "arguments": {"tasks": cleaned_tasks}}, ensure_ascii=False),
                        })
                        loop_messages.append({
                            "role": "user",
                            "content": (
                                "[SYSTEM_GUARD] মাত্র ১টি কাজের জন্য বা প্রশ্ন/রিপোর্টের জন্য কখনোই plan ব্যবহার করবেন না! "
                                "সরাসরি সঠিক MCP টুল (যেমন list_purchases, list_sales, list_collections, get_daily_cash_report, create_expense) কল করুন।"
                            ),
                        })
                        break
                    parse_error_text = reply_text
                    stop_loop = True
                    break
                if allow_plan and len(cleaned_tasks) >= 2:
                    # Guard J: block multi-customer/collection `plan` when user explicitly commanded one cash-out + reason
                    if is_explicit_single_cash_out_with_reason(current_user_text or user_context_text):
                        if single_plan_retries < 1:
                            single_plan_retries += 1
                            loop_messages.append({
                                "role": "assistant",
                                "content": json.dumps({"tool": "plan", "arguments": {"tasks": cleaned_tasks}}, ensure_ascii=False),
                            })
                            loop_messages.append({
                                "role": "user",
                                "content": (
                                    "[SYSTEM_GUARD] ইউজার একাধিক কাস্টমারের কালেকশন চাননি — কোটেশন/রিজনের ভেতরের নাম ও অঙ্কগুলো "
                                    "একটি ক্যাশ আউটের 'reason'! plan বা create_collection ব্যবহার না করে সরাসরি একবার "
                                    "create_cash_out(amount=..., reason=...) কল করুন।"
                                ),
                            })
                            break
                        final_clarify_msg = (
                            "⚠️ ক্যাশ আউট অনুরোধটি সরাসরি প্রসেস করা যায়নি — ক্যাশ আউটের পরিমাণ ও কারণটি আবার স্পষ্ট করে দেবেন?"
                        )
                        stop_loop = True
                        break
                    # Guard H: block fabricated currency amounts inside `plan` tasks not present in user/observed text
                    plan_blob = "\n".join(cleaned_tasks)
                    plan_money = re.findall(
                        r"(?:৳\s*[\d০-৯][,\d০-৯.]*|[\d০-৯][,\d০-৯.]*\s*টাকা)",
                        plan_blob,
                    )
                    allowed_nums = _extract_ascii_numbers(user_context_text) | prior_obs_balances
                    fab_val: Optional[float] = None
                    for pm in plan_money:
                        for pv in _extract_ascii_numbers(pm):
                            if pv > 0 and not _num_in_set(pv, allowed_nums):
                                fab_val = pv
                                break
                        if fab_val is not None:
                            break
                    if fab_val is not None and mcp_url and api_key and not conn_error:
                        if plan_guard_retries < 1:
                            plan_guard_retries += 1
                            loop_messages.append({
                                "role": "assistant",
                                "content": json.dumps({"tool": "plan", "arguments": {"tasks": cleaned_tasks}}, ensure_ascii=False),
                            })
                            loop_messages.append({
                                "role": "user",
                                "content": (
                                    f"[SYSTEM_GUARD] পূর্বের কথা বা লাইভ ফলাফলে {fab_val:g} টাকার উল্লেখ নেই — plan-এ কখনোই অনুমান করে "
                                    "কোনো টাকার অঙ্ক লিখবেন না! আগে list_collections / list_cash_outs / "
                                    "get_customer_ledger দিয়ে আজকের আসল পরিমাণ দেখে নিন, অথবা ইউজারকে clarify করুন।"
                                ),
                            })
                            break
                        final_clarify_msg = (
                            f"⚠️ টাস্ক তালিকায় উল্লেখিত ৳{fab_val:,.0f} টাকার উৎস নিশ্চিত করা যায়নি। "
                            "অনুগ্রহ করে সঠিক টাকার পরিমাণ উল্লেখ করে বলবেন?"
                        )
                        stop_loop = True
                        break
                    plan_tasks = cleaned_tasks
                    if emit is not None:
                        emit({"type": "plan", "tasks": plan_tasks})
                        emit({
                            "type": "agent_step",
                            "id": f"plan_{step_idx}",
                            "status": "done",
                            "statusBanner": "কাজের তালিকা সাজানো হয়েছে",
                            "label": f"ধাপে ধাপে কাজের পরিকল্পনা ({len(plan_tasks)}টি কাজ)",
                            "tool": "plan",
                            "preview": " · ".join(plan_tasks[:3]) + ("…" if len(plan_tasks) > 3 else ""),
                        })
                    stop_loop = True
                    break
                parse_error_text = reply_text
                stop_loop = True
                break

            if tname == "reply":
                cand_msg = str(raw_args.get("message") or "").strip()
                # Guard F: never allow zero-tool replies that fabricate ৳ / টাকা financial numbers
                if not exec_records and mcp_url and api_key and not conn_error and cand_msg:
                    money_matches = re.findall(
                        r"(?:৳\s*[\d০-৯][,\d০-৯.]*|[\d০-৯][,\d০-৯.]*\s*টাকা)",
                        cand_msg,
                    )
                    if money_matches:
                        user_nums = _extract_ascii_numbers(current_user_text)
                        fabricated = False
                        for mm in money_matches:
                            for rv in _extract_ascii_numbers(mm):
                                if rv > 0 and not _num_in_set(rv, user_nums):
                                    fabricated = True
                                    break
                            if fabricated:
                                break
                        if fabricated:
                            if zero_tool_guard_retries < 1:
                                zero_tool_guard_retries += 1
                                loop_messages.append({
                                    "role": "assistant",
                                    "content": json.dumps({"tool": "reply", "arguments": raw_args}, ensure_ascii=False),
                                })
                                loop_messages.append({
                                    "role": "user",
                                    "content": (
                                        "[SYSTEM_GUARD] কোনো টুল কল না করে টাকার অঙ্ক বা রিপোর্ট বলা নিষিদ্ধ! "
                                        "আগের চ্যাট বা অনুমান থেকে কোনো সংখ্যা বলবেন না। "
                                        "সঠিক লাইভ MCP টুল (যেমন get_daily_cash_report, get_cash_book, "
                                        "get_customer_ledger, get_supplier_ledger, list_expenses) কল করে আসল তথ্য আনুন।"
                                    ),
                                })
                                break
                            cand_msg = "দুঃখিত, লাইভ ডাটাবেজ থেকে তথ্য আনা যায়নি — অনুগ্রহ করে নির্দিষ্ট তারিখ বা নাম উল্লেখ করে আবার জিজ্ঞেস করুন।"
                final_reply_msg = cand_msg
                stop_loop = True
                break

            if tname == "clarify":
                final_clarify_msg = str(raw_args.get("question") or "").strip()
                stop_loop = True
                break

            if not agent_mode_enabled:
                summaries.append(
                    "⚠️ **Agent মোড বন্ধ আছে** (বর্তমানে সাধারণ Chat মোড চালু) — "
                    "লাইভ ব্যবসার হিসাব, নগদ বা ডাটাবেজ চেক করতে চ্যাট বক্সের নিচের **Agent** বাটনটি চালু করুন।"
                )
                stop_loop = True
                break

            if conn_error or not mcp_url or not api_key:
                err_msg = conn_error or "সেটিংস থেকে টার্গেট সার্ভার URL ও MCP API Key দিন।"
                exec_records.append({
                    "tool": tname,
                    "arguments": raw_args,
                    "mapping_notes": [],
                    "mcp_result": {
                        "ok": False,
                        "is_error": True,
                        "data": {"error": "target_config_error", "message": err_msg},
                        "error": err_msg,
                    },
                })
                summaries.append(f"❌ কানেকশন সেটিংস এরর: {err_msg}")
                stop_loop = True
                break

            norm_args, mapping_notes = normalize_args_with_live_db(
                tname, raw_args, mcp_url, api_key, source_text=current_user_text or user_context_text
            )
            call_sig = (tname, json.dumps(norm_args, sort_keys=True, ensure_ascii=False))
            if call_sig in seen_calls:
                stop_loop = True
                break
            seen_calls.add(call_sig)

            agent_step_id = f"step_{step_label_prefix}{step_idx}_{len(exec_records)}"
            step_icon, step_banner, step_label = _describe_agent_step(tname, norm_args)
            if emit is not None:
                emit({
                    "type": "agent_step",
                    "id": agent_step_id,
                    "status": "running",
                    "statusBanner": step_banner,
                    "label": step_label,
                    "tool": step_icon,
                })

            if tname == "reconcile_customer_daily_sales":
                rec_block = _is_ungrounded_reconcile_query(current_user_text or user_context_text)
                if rec_block:
                    mcp_res = {
                        "ok": False,
                        "is_error": True,
                        "data": {"error_type": "read_only_query"},
                        "error": rec_block,
                    }
                else:
                    mcp_res = _request_tool_approval(
                        tname, norm_args, emit, approval_ctx, agent_step_id, mcp_url=mcp_url, api_key=api_key
                    )
                    if mcp_res is None:
                        mcp_res = _execute_reconcile_customer_daily_sales(
                            norm_args, mcp_url, api_key, mapping_notes, source_text=current_user_text or user_context_text
                        )
            else:
                mcp_res = _guard_entity_call(
                    tname,
                    raw_args,
                    norm_args,
                    mcp_url,
                    api_key,
                    user_context_text=user_context_text,
                    current_user_text=current_user_text,
                    prior_obs_balances=prior_obs_balances,
                    prior_suppliers=prior_suppliers,
                )
                if mcp_res is None:
                    mcp_res = _request_tool_approval(
                        tname, norm_args, emit, approval_ctx, agent_step_id, mcp_url=mcp_url, api_key=api_key
                    )
                if mcp_res is None:
                    mcp_res = call_mcp(tname, norm_args, mcp_url, api_key)
                    if (
                        tname == "get_collection_cash_out_status"
                        and mcp_res.get("ok")
                        and isinstance(mcp_res.get("data"), dict)
                    ):
                        mcp_res["data"] = reconcile_collection_cash_out_status(mcp_res["data"])
                    if (
                        tname in ("search_suppliers", "search_customers")
                        and mcp_res.get("ok")
                        and isinstance(mcp_res.get("data"), dict)
                        and not (mcp_res["data"].get("items") or [])
                        and norm_args.get("search")
                    ):
                        fb_items = _fuzzy_fallback_search(
                            tname, str(norm_args.get("search") or ""), mcp_url, api_key
                        )
                        if fb_items:
                            mcp_res = {
                                "ok": True,
                                "is_error": False,
                                "data": {
                                    "items": fb_items,
                                    "total": len(fb_items),
                                    "fuzzy_fallback": True,
                                },
                            }
                    if tname in CATALOG_MUTATING_TOOLS and mcp_res.get("ok"):
                        invalidate_db_cache(mcp_url, api_key)

            # Record observed balances & active suppliers in this ReAct loop
            if mcp_res.get("ok") and isinstance(mcp_res.get("data"), dict):
                d_obs = mcp_res["data"]
                if tname in ("search_suppliers", "create_purchase", "get_supplier_ledger", "create_supplier_payment"):
                    for s_cand in (
                        [d_obs.get("supplier")]
                        + ([d_obs.get("purchase")] if isinstance(d_obs.get("purchase"), dict) else [])
                        + (d_obs.get("items") or [])
                    ):
                        if isinstance(s_cand, dict):
                            sn = str(s_cand.get("supplier_name") or s_cand.get("name") or "").strip()
                            if sn and sn not in prior_suppliers:
                                prior_suppliers.append(sn)
                    arg_sn = str(norm_args.get("supplier") or "").strip()
                    if arg_sn and arg_sn not in prior_suppliers:
                        prior_suppliers.append(arg_sn)
                for b_obj in ([d_obs.get("customer")] if isinstance(d_obs.get("customer"), dict) else []) + (d_obs.get("items") or []):
                    if isinstance(b_obj, dict):
                        for bk in ("current_balance", "current_due"):
                            bv = _to_float_or_none(b_obj.get(bk))
                            if bv is not None and bv > 0:
                                prior_obs_balances.add(bv)

                # Attach live updated balance & cash-in-hand right on create_collection / create_sale receipts
                if tname in ("create_collection", "create_sale") and not mcp_res.get("already_exists"):
                    try:
                        c_ref = None
                        if isinstance(d_obs.get("collection"), dict):
                            c_ref = d_obs["collection"].get("customer_id") or d_obs["collection"].get("customer_name")
                        elif isinstance(d_obs.get("sale"), dict):
                            c_ref = d_obs["sale"].get("customer_id") or d_obs["sale"].get("customer_name")
                        c_ref = c_ref or norm_args.get("customer")
                        if c_ref:
                            ld = call_mcp("get_customer_ledger", {"customer": str(c_ref)}, mcp_url, api_key)
                            if ld.get("ok") and isinstance(ld.get("data"), dict) and isinstance(ld["data"].get("customer"), dict):
                                d_obs["_post_customer_balance"] = ld["data"]["customer"].get("current_balance")
                        if tname == "create_collection" and str(norm_args.get("payment_method") or "cash").lower() == "cash":
                            cb = call_mcp("get_cash_book", {}, mcp_url, api_key)
                            if cb.get("ok") and isinstance(cb.get("data"), dict) and cb["data"].get("cash_in_hand") is not None:
                                d_obs["_post_cash_in_hand"] = cb["data"].get("cash_in_hand")
                    except Exception:
                        pass
                elif tname == "create_supplier_payment" and not mcp_res.get("already_exists"):
                    try:
                        sp_obj = d_obs.get("payment") or d_obs.get("supplier_payment") or {}
                        s_ref = (
                            (sp_obj.get("supplier_id") or sp_obj.get("supplier_name"))
                            if isinstance(sp_obj, dict)
                            else None
                        ) or norm_args.get("supplier")
                        if s_ref:
                            sld = call_mcp("get_supplier_ledger", {"supplier": str(s_ref)}, mcp_url, api_key)
                            if sld.get("ok") and isinstance(sld.get("data"), dict) and isinstance(sld["data"].get("supplier"), dict):
                                d_obs["_post_supplier_balance"] = sld["data"]["supplier"].get("current_balance")
                        if str(norm_args.get("payment_method") or "cash").lower() == "cash":
                            cb = call_mcp("get_cash_book", {}, mcp_url, api_key)
                            if cb.get("ok") and isinstance(cb.get("data"), dict) and cb["data"].get("cash_in_hand") is not None:
                                d_obs["_post_cash_in_hand"] = cb["data"].get("cash_in_hand")
                    except Exception:
                        pass

            err_type = str((mcp_res.get("data") or {}).get("error_type") or "") if isinstance(mcp_res.get("data"), dict) else ""
            if err_type in ("user_rejected", "user_cancelled", "timeout"):
                step_summary = f"⛔ {step_label} বাতিল করা হয়েছে ({mcp_res.get('error') or 'পারমিশন দেওয়া হয়নি'})।"
                summaries.append(step_summary)
                exec_records.append({
                    "tool": tname,
                    "arguments": norm_args,
                    "mapping_notes": mapping_notes,
                    "mcp_result": mcp_res,
                    "summary_bn": step_summary,
                })
                if emit is not None:
                    emit({
                        "type": "agent_step",
                        "id": agent_step_id,
                        "status": "done",
                        "statusBanner": "অনুমতি না দেওয়ায় কাজটি বাতিল",
                        "label": step_label,
                        "tool": step_icon,
                        "preview": "⛔ অনুমতি দেওয়া হয়নি — বাতিল",
                    })
                    emit({
                        "type": "step_done",
                        "step": step_idx,
                        "tool": tname,
                        "ok": False,
                        "summary_bn": step_summary,
                    })
                stop_loop = True
                break

            step_summary = format_mcp_result_bn(tname, norm_args, mcp_res, mapping_notes)
            if step_summary:
                summaries.append(step_summary)
            exec_records.append({
                "tool": tname,
                "arguments": norm_args,
                "mapping_notes": mapping_notes,
                "mcp_result": mcp_res,
                "summary_bn": step_summary,
            })
            if emit is not None:
                emit({
                    "type": "agent_step",
                    "id": agent_step_id,
                    "status": "done",
                    "statusBanner": step_banner,
                    "label": step_label,
                    "tool": step_icon,
                    "preview": _clean_step_preview(step_summary),
                })
                emit({
                    "type": "step_done",
                    "step": step_idx,
                    "tool": tname,
                    "ok": bool(mcp_res.get("ok")),
                    "summary_bn": step_summary,
                })

            if tname == "reconcile_customer_daily_sales":
                rdata = mcp_res.get("data") if isinstance(mcp_res.get("data"), dict) else {}
                if rdata.get("needs_clarify") and rdata.get("clarify_question"):
                    final_clarify_msg = str(rdata["clarify_question"])
                    stop_loop = True
                    break
                if mcp_res.get("ok"):
                    stop_loop = True
                    break

            if tname == "reconcile_daily_cash":
                if (
                    mcp_res.get("ok")
                    and isinstance(mcp_res.get("data"), dict)
                    and mcp_res["data"].get("ready_to_commit") is True
                ):
                    pending_commit_args = copy.deepcopy(norm_args)
                stop_loop = True
                break

            # Zero-loss latency optimization: skip redundant Step-2 LLM synthesis after clean atomic write(s)
            # OR clean standalone read-only queries (already formatted cleanly in Bengali by format_mcp_result_bn).
            _TERMINAL_WRITES = {
                "create_sale",
                "create_collection",
                "create_expense",
                "create_cash_out",
                "add_cash_sale_remainder",
            }
            _TERMINAL_READS = {
                "list_expenses", "list_collections", "list_cash_outs",
                "list_sales", "list_purchases", "list_supplier_payments", "list_farm_payments",
                "get_daily_cash_report", "get_cash_book", "get_daily_summary",
                "get_daily_stock_report", "get_stock_summary", "get_due_summary",
                "get_customer_dues_summary", "get_collection_report", "get_farm_report",
                "get_collection_cash_out_status", "get_customer_ledger", "get_supplier_ledger",
                "get_customer_snapshot", "get_dashboard_summary",
            }
            is_cash_in_hand_only = bool(
                tname == "get_business_context"
                and mcp_res.get("ok")
                and isinstance(mcp_res.get("data"), dict)
                and isinstance(mcp_res["data"].get("cash_book"), dict)
                and mcp_res["data"]["cash_book"].get("cash_in_hand") is not None
                and re.search(r"(?:হাতে\s*নগদ|নগদ\s*কত|ক্যাশ\s*ইন\s*হ্যান্ড|cash[\s_-]*in[\s_-]*hand|হাতে\s*কত\s*টাকা)", current_user_text or "", re.I)
                and not re.search(r"(?:বিক্রি|খরচ|কালেকশন|ক্যাশ\s*আউট|স্টক|রিপোর্ট|অ্যাড|এড|এন্ট্রি|সেভ)", current_user_text or "", re.I)
            )
            prompt_has_pending_write = bool(
                re.search(
                    r"(?:অ্যাড|এড|এন্ট্রি|সেভ|যুক্ত|বিক্রি|খরচ|কালেকশন|ক্যাশ\s*আউট|ক্যাশআউট|পেমেন্ট|রিটার্ন)\s*(?:করে\s*(?:দাও|দিন)|কর(?:ো|ুন|েন)(?=\s|$|[,.!?])|কর(?=\s|$)|দাও|দিন)",
                    current_user_text or "",
                    re.I,
                )
            )
            is_clean_terminal_write = (
                tname in _TERMINAL_WRITES
                and mcp_res.get("ok")
                and not mcp_res.get("already_exists")
                and not (tname == "add_cash_sale_remainder" and bool(norm_args.get("dry_run")))
            )
            is_clean_terminal_read = bool(
                mcp_res.get("ok")
                and not prompt_has_pending_write
                and step_summary
                and (tname in _TERMINAL_READS or is_cash_in_hand_only)
            )
            if not (is_clean_terminal_write or is_clean_terminal_read):
                step_all_terminal_writes = False

            step_tool_calls_meta.append({
                "type": "function",
                "function": {"name": tname, "arguments": raw_args},
            })
            step_tool_responses.append(_compact_tool_result(tname, mcp_res))

        if stop_loop:
            break
        if step_tool_calls_meta and step_all_terminal_writes:
            break
        if step_tool_calls_meta:
            raw_clean = re.sub(r"<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>", "", reply_text).strip()
            raw_no_think = raw_clean.split("</think>", 1)[1].strip() if "</think>" in raw_clean else raw_clean
            assistant_turn: Dict[str, Any] = {
                "role": "assistant",
                "content": clean_text or "",
                "tool_calls": step_tool_calls_meta,
            }
            if raw_no_think and "<tool_call>" in raw_no_think:
                assistant_turn["raw_qwen_content"] = raw_no_think
            if reasoning_text:
                assistant_turn["reasoning_content"] = reasoning_text
            loop_messages.append(assistant_turn)
            for t_resp in step_tool_responses:
                loop_messages.append({
                    "role": "tool",
                    "content": t_resp,
                })

    has_failed_step = any(
        not (r.get("mcp_result") or {}).get("ok", True) for r in exec_records
    )
    wrote_ok = any(
        (r.get("tool") in WRITE_TOOLS)
        and (r.get("mcp_result") or {}).get("ok")
        and not (r.get("mcp_result") or {}).get("already_exists")
        for r in exec_records
    )
    if wrote_ok:
        has_failed_step = False
    return {
        "plan_tasks": plan_tasks,
        "exec_records": exec_records,
        "summaries": summaries,
        "raw_trace": raw_trace,
        "pending_commit_args": pending_commit_args,
        "final_reply_msg": final_reply_msg,
        "final_clarify_msg": final_clarify_msg,
        "parse_error_text": parse_error_text,
        "has_failed_step": has_failed_step,
        "wrote_ok": wrote_ok,
        "total_tokens": total_tokens,
        "total_elapsed": total_elapsed,
    }


def _is_garbled_bn(text: str) -> bool:
    """Detect broken subword mixes, repeated-char loops, or replacement chars in LLM Bengali text."""
    if not text:
        return False
    if "\ufffd" in text:
        return True
    if re.search(r"(.{1,4}?)\1{11,}", text, re.DOTALL):
        return True
    if re.search(
        r"[\u0980-\u09FF]{1,3}\s+(?!(?:ok|yes|no|tk|taka|pcs|egg|eggs|cash|due|paid|bank|bkash|nagad|page|date)\b)[a-z]{2,6}\?",
        text,
    ):
        return True
    if re.search(r"[\u0980-\u09FF][A-Za-z]{2,}|[A-Za-z]{2,}[\u0980-\u09FF]", text):
        return True
    return False


def _sanitize_clarify_after_error(
    clarify_msg: str, exec_records: List[Dict[str, Any]]
) -> str:
    """Replace garbled clarifies after known backend errors (e.g. collection exceed balance) cleanly."""
    for rec in reversed(exec_records):
        mres = rec.get("mcp_result") or {}
        if mres.get("ok"):
            continue
        err = str(mres.get("error") or "")
        bal_m = re.search(r"outstanding balance\s*\(([0-9]+(?:\.[0-9]+)?)\)", err, re.I)
        if bal_m:
            bal = float(bal_m.group(1))
            cust = str((rec.get("arguments") or {}).get("customer") or "কাস্টমার")
            if _is_garbled_bn(clarify_msg) or not clarify_msg:
                return f"{cust}-এর বর্তমান বাকি {_fmt_money(bal)} টাকা — সর্বোচ্চ {_fmt_money(bal)} টাকা কালেকশন এন্ট্রি করবো?"
    if _is_garbled_bn(clarify_msg):
        return "দয়া করে সঠিক সংখ্যা/তথ্য আরেকবার লিখবেন?"
    return clarify_msg


def _summarize_react_outcome(res: Dict[str, Any]) -> str:
    """Render concise truthful Bengali text for a single _run_react_sequence result."""
    summaries = [s for s in res["summaries"] if s]
    exec_records = res.get("exec_records") or []
    write_summaries = [
        str(r.get("summary_bn") or "").strip()
        for r in exec_records
        if (r.get("tool") in WRITE_TOOLS)
        and (r.get("mcp_result") or {}).get("ok")
        and not (r.get("mcp_result") or {}).get("already_exists")
        and str(r.get("summary_bn") or "").strip()
    ]
    wrote_ok = bool(res.get("wrote_ok") or write_summaries)

    if res["parse_error_text"] and not exec_records:
        return "⚠️ কথাটি ঠিকভাবে প্রসেস করা যায়নি। আরেকটু স্পষ্ট করে লিখবেন?"
    if res["final_clarify_msg"]:
        clean_q = _sanitize_clarify_after_error(res["final_clarify_msg"], exec_records)
        if wrote_ok and write_summaries:
            return "\n\n".join(write_summaries) + "\n\n" + clean_q
        return ("\n".join(summaries) + "\n\n" + clean_q) if summaries else clean_q
    if wrote_ok and write_summaries:
        return "\n\n".join(write_summaries)
    if res["final_reply_msg"]:
        if _is_garbled_bn(res["final_reply_msg"]):
            return "\n\n".join(summaries) if summaries else "⚠️ উত্তরটি সঠিকভাবে তৈরি হয়নি, অনুগ্রহ করে আবার চেষ্টা করুন।"
        return res["final_reply_msg"]
    if summaries:
        return "\n\n".join(summaries)
    return "⚠️ কাজটি সম্পন্ন করা যায়নি।"


def _build_json_history_turn(exec_records: List[Dict[str, Any]], clarify_msg: Optional[str], summary_bn: str) -> str:
    """Serialize assistant history as clean natural Bengali text preserving entity/sale context for Qwen3.5."""
    ctx_tags: List[str] = []
    for rec in exec_records:
        t = rec.get("tool") or ""
        args = rec.get("arguments") or {}
        mres = rec.get("mcp_result") or {}
        data = mres.get("data") if isinstance(mres.get("data"), dict) else {}
        if t.startswith("search_") and args.get("search"):
            ctx_tags.append(f"{t}('{args['search']}')={data.get('total', '?')}")
        if isinstance(data.get("sale"), dict):
            s = data["sale"]
            inv = s.get("invoice_no") or ""
            cname = s.get("customer_name") or data.get("customer_name") or args.get("customer") or ""
            ctx_tags.append(
                f"sale:#{inv}({cname}, মোট={s.get('grand_total')}, জমা={s.get('paid_amount')}, বাকি={s.get('due_amount')}, status={s.get('payment_status')})"
            )
        if isinstance(data.get("collection"), dict):
            col = data["collection"]
            cname = col.get("customer_name") or args.get("customer") or ""
            ctx_tags.append(f"col:{cname}={col.get('amount') or args.get('amount')}")
        elif t == "create_collection" and args.get("customer"):
            ctx_tags.append(f"col:{args.get('customer')}={args.get('amount')}")
        if isinstance(data.get("cash_out"), dict):
            co = data["cash_out"]
            ctx_tags.append(f"cash_out:{co.get('reason') or args.get('customer') or ''}={co.get('amount') or args.get('amount')}")
        elif isinstance(data.get("expense"), dict):
            ex = data["expense"]
            ctx_tags.append(f"exp:{ex.get('category_name') or args.get('category') or ''}={ex.get('amount') or args.get('amount')}")
        for ek, ck in (("customer", "customer_code"), ("product", "product_code"), ("supplier", "supplier_code"), ("category", "name")):
            obj = data.get(ek)
            if isinstance(obj, dict) and obj.get("name"):
                code = obj.get(ck) or ""
                ctx_tags.append(f"{ek}:{obj['name']}({code})" if code and code != obj["name"] else f"{ek}:{obj['name']}")
    ctx_note = f" [প্রসঙ্গ: {', '.join(ctx_tags[:12])}]" if ctx_tags else ""
    if clarify_msg:
        return (clarify_msg + ctx_note).strip()
    base = (summary_bn or "").strip()[:950]
    return (base + ctx_note).strip() if ctx_note and "[প্রসঙ্গ:" not in base else base


def _execute_chat_pipeline(
    req: ChatRequest,
    emit: Optional[Any] = None,
    approval_ctx: Optional[ApprovalContext] = None,
) -> Dict[str, Any]:
    """Run Qwen3.5 XML tool-calling ReAct loop (up to MAX_REACT_STEPS) or `plan` batch execution."""
    if approval_ctx is None:
        approval_ctx = ApprovalContext(auto_approve=req.auto_approve)
    user_messages = [m for m in req.messages if m.role == "user" and m.content.strip()]
    if not user_messages:
        raise HTTPException(status_code=400, detail="At least one user message is required.")

    trimmed = [
        {"role": m.role, "content": m.content.strip()}
        for m in req.messages[-16:]
        if m.content.strip()
    ]
    last_user_chars = len(trimmed[-1]["content"])
    requested_tokens = max(req.max_new_tokens, 1536 if last_user_chars > 350 else req.max_new_tokens)
    max_new_tokens = max(64, min(requested_tokens, 2048))

    is_agent_mode = req.mode != "chat"
    mcp_url: Optional[str] = None
    api_key: Optional[str] = None
    conn_error: Optional[str] = None
    if is_agent_mode:
        try:
            mcp_url, api_key, _ = resolve_target_connection(
                req.target_url, req.mcp_api_key, req.mcp_config_json
            )
        except ValueError as exc:
            conn_error = str(exc)

    orig_user_context = "\n".join(
        m["content"] for m in trimmed if m.get("role") in ("user", "assistant")
    )
    trimmed_for_model = (
        _annotate_live_entities_for_model(trimmed, mcp_url, api_key)
        if is_agent_mode
        else trimmed
    )
    sys_prompt = build_hisab_system_prompt(mcp_url, api_key) if is_agent_mode else (
        "আপনি Next Egg AI (Qwen3.5-4B) — একজন বাংলা ও ইংরেজি ব্যবসায়িক সহকারী। "
        "[AGENT_MODE: OFF] বর্তমানে Agent মোড বন্ধ, তাই কোনো ডেটাবেস/MCP টুল কল করবেন না এবং অনুমান করে টাকার হিসাব দেবেন না; "
        "লাইভ হিসাব চাইলে ইউজারকে নিচের Agent বাটনটি চালু করতে বলুন, আর সাধারণ প্রশ্নের সরাসরি বাংলায় উত্তর দিন।"
    )
    top = _run_react_sequence(
        trimmed_for_model, sys_prompt, max_new_tokens, req.thinking, mcp_url, api_key, conn_error,
        allow_plan=is_agent_mode, emit=emit,
        user_context_text=orig_user_context,
        current_user_text=trimmed[-1]["content"],
        approval_ctx=approval_ctx,
        agent_mode_enabled=is_agent_mode,
    )

    if top["plan_tasks"]:
        tasks = top["plan_tasks"]
        all_exec: List[Dict[str, Any]] = []
        all_traces: List[str] = list(top["raw_trace"])
        total_tokens = top["total_tokens"]
        total_elapsed = top["total_elapsed"]
        task_lines: List[str] = []
        done_cnt = 0
        clarify_cnt = 0
        fail_cnt = 0
        pending_commit_args = None

        for idx, sub_text in enumerate(tasks, 1):
            if approval_ctx and approval_ctx.cancel_event.is_set():
                break
            sub_sys = build_hisab_system_prompt(mcp_url, api_key)
            sub_res = _run_react_sequence(
                [{"role": "user", "content": sub_text}],
                sub_sys,
                min(max_new_tokens, 512),
                req.thinking,
                mcp_url,
                api_key,
                conn_error,
                allow_plan=False,
                emit=emit,
                step_label_prefix=f"কাজ {idx}/{len(tasks)} · ",
                user_context_text=orig_user_context,
                current_user_text=sub_text,
                approval_ctx=approval_ctx,
            )
            all_exec.extend(sub_res["exec_records"])
            all_traces.extend(sub_res["raw_trace"])
            total_tokens += sub_res["total_tokens"]
            total_elapsed += sub_res["total_elapsed"]
            if sub_res["pending_commit_args"]:
                pending_commit_args = sub_res["pending_commit_args"]

            sub_wrote_ok = bool(sub_res.get("wrote_ok")) or any(
                (r.get("tool") in WRITE_TOOLS)
                and (r.get("mcp_result") or {}).get("ok")
                and not (r.get("mcp_result") or {}).get("already_exists")
                for r in sub_res["exec_records"]
            )
            expects_write = bool(
                not re.search(r"(তালিকা|তালিকাভুক্ত|দেখাও|দাও|বলো|রিপোর্ট|হিসাব|কয়জন|কয়জন)", sub_text)
                and re.search(r"(বিক্রি|খরচ|কালেকশন|ক্রয়|কেনা|ক্যাশ আউট|পেমেন্ট|রিটার্ন|অ্যাড|যুক্ত|এন্ট্রি|সেল|বাকি)", sub_text)
            )
            sub_msg = _summarize_react_outcome(sub_res).replace("\n", " ").strip()
            if sub_wrote_ok:
                done_cnt += 1
                task_lines.append(f"{idx}. {sub_msg}")
            elif sub_res["final_clarify_msg"] and not sub_res["has_failed_step"]:
                clarify_cnt += 1
                task_lines.append(f"{idx}. ❓ {sub_text} — {sub_msg}")
            elif (
                sub_res["has_failed_step"]
                or (sub_res["parse_error_text"] and not sub_res["exec_records"])
                or (expects_write and not sub_wrote_ok)
            ):
                fail_cnt += 1
                fail_note = sub_msg if sub_msg else "আসল এন্ট্রি সেভ হয়নি।"
                if expects_write and not sub_wrote_ok and "আসল" not in fail_note and "❌" not in fail_note and "⛔" not in fail_note:
                    fail_note += " (মূল রাইট টুল সম্পন্ন হয়নি)"
                task_lines.append(f"{idx}. ❌ {sub_text} — {fail_note}")
            else:
                done_cnt += 1
                task_lines.append(f"{idx}. {sub_msg}")

        header_parts = [f"📋 মোট {len(tasks)}টি কাজের মধ্যে {done_cnt}টি সম্পন্ন"]
        if clarify_cnt:
            header_parts.append(f"{clarify_cnt}টি তথ্য অস্পষ্ট")
        if fail_cnt:
            header_parts.append(f"{fail_cnt}টি ব্যর্থ")
        summary_bn = " | ".join(header_parts) + ":\n\n" + "\n".join(task_lines)
        has_failed_step = fail_cnt > 0
        return {
            "reply": all_traces[0] if len(all_traces) == 1 else "\n".join(all_traces),
            "history_content": _build_json_history_turn(all_exec, None, summary_bn),
            "summary_bn": summary_bn,
            "elapsed_sec": round(total_elapsed, 2),
            "tokens": total_tokens,
            "pending_commit_args": pending_commit_args,
            "tools_executed": all_exec,
            "tool": f"plan (×{len(tasks)} / {len(all_exec)} calls)",
            "arguments": {"tasks": tasks},
            "mcp_result": {
                "ok": not has_failed_step,
                "multi": [{"tool": r["tool"], "result": r.get("mcp_result")} for r in all_exec],
            },
        }

    exec_records = top["exec_records"]
    raw_trace = top["raw_trace"]
    has_failed_step = top["has_failed_step"]
    summary_bn = _summarize_react_outcome(top)

    resp_payload: Dict[str, Any] = {
        "reply": raw_trace[-1] if len(raw_trace) == 1 else "\n".join(raw_trace),
        "history_content": _build_json_history_turn(exec_records, top.get("final_clarify_msg"), summary_bn),
        "summary_bn": summary_bn,
        "elapsed_sec": round(top["total_elapsed"], 2),
        "tokens": top["total_tokens"],
        "pending_commit_args": top["pending_commit_args"],
        "tools_executed": exec_records,
    }

    if len(exec_records) == 1:
        resp_payload["tool"] = exec_records[0]["tool"]
        resp_payload["arguments"] = exec_records[0]["arguments"]
        resp_payload["mcp_result"] = exec_records[0]["mcp_result"]
    elif len(exec_records) > 1:
        resp_payload["tool"] = f"{exec_records[0]['tool']} (×{len(exec_records)})"
        resp_payload["arguments"] = [r["arguments"] for r in exec_records]
        resp_payload["mcp_result"] = {
            "ok": not has_failed_step,
            "multi": [
                {"tool": r["tool"], "result": r.get("mcp_result")}
                for r in exec_records
            ],
        }
    elif top["final_clarify_msg"] is not None:
        resp_payload["tool"] = "clarify"
        resp_payload["arguments"] = {"question": top["final_clarify_msg"]}
        resp_payload["mcp_result"] = None
    elif top["final_reply_msg"] is not None:
        resp_payload["tool"] = "reply"
        resp_payload["arguments"] = {"message": top["final_reply_msg"]}
        resp_payload["mcp_result"] = None

    return resp_payload
