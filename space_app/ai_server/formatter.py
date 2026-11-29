"""Model JSON repair/parsing, Bengali receipt/report formatting, and ReAct observation compaction."""

import json
import re
from typing import Any, Dict, List, Optional

from .config import BN_TO_EN_DIGITS, SLM_OPENAI_TOOLS
from .mcp_client import _prioritize_real_items

def _to_float_or_none(val: Any) -> Optional[float]:
    """Parse float or Bengali-digit string safely; return None if absent/invalid."""
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        s = str(val).strip().translate(BN_TO_EN_DIGITS).replace(",", "")
        return float(s)
    except (TypeError, ValueError):
        return None


def _repair_json_brackets(text: str) -> str:
    """Repair missing or prematurely closed JSON brackets/braces outside string literals."""
    pairs = {"{": "}", "[": "]"}
    closers = {"}": "{", "]": "["}
    stack: List[str] = []
    out: List[str] = []
    in_string = False
    escaped = False

    for ch in text:
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
        elif ch in pairs:
            stack.append(ch)
            out.append(ch)
        elif ch in closers:
            expected_open = closers[ch]
            if stack and stack[-1] == expected_open:
                stack.pop()
                out.append(ch)
            elif len(stack) >= 2 and stack[-2] == expected_open:
                missing_close = pairs[stack.pop()]
                out.append(missing_close)
                stack.pop()
                out.append(ch)
            # Ignore stray unmatched closing brackets outside strings
        else:
            out.append(ch)

    if in_string:
        out.append('"')
    while stack:
        out.append(pairs[stack.pop()])
    return "".join(out)


def parse_model_json_output(raw_reply: str) -> Optional[List[Dict[str, Any]]]:
    """Extract normalized list of tool calls from single-tool or multi-tool model JSON."""
    clean = re.sub(r"<think>[\s\S]*?</think>", "", raw_reply).strip()
    fence = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", clean, re.IGNORECASE)
    if fence:
        clean = fence.group(1).strip()
    if not clean.startswith("{"):
        start = clean.find("{")
        end = clean.rfind("}")
        if start != -1 and end > start:
            clean = clean[start : end + 1]
    parsed = None
    for candidate in (clean, _repair_json_brackets(clean)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                parsed = obj
                break
        except Exception:
            continue
    if not parsed:
        return None
    if isinstance(parsed.get("tool"), str):
        args = parsed.get("arguments")
        return [{"tool": parsed["tool"], "arguments": args if isinstance(args, dict) else {}}]
    if isinstance(parsed.get("tools"), list) and parsed["tools"]:
        calls: List[Dict[str, Any]] = []
        for item in parsed["tools"]:
            if isinstance(item, dict) and isinstance(item.get("tool"), str):
                args = item.get("arguments")
                calls.append({"tool": item["tool"], "arguments": args if isinstance(args, dict) else {}})
        return calls or None
    return None


_SLM_PARAM_TYPES: Dict[str, Dict[str, str]] = {}
for _tdef in SLM_OPENAI_TOOLS:
    _fn = _tdef.get("function") or {}
    _fname = str(_fn.get("name") or "")
    _props = (_fn.get("parameters") or {}).get("properties") or {}
    if _fname:
        _SLM_PARAM_TYPES[_fname] = {
            str(pk): str(pv.get("type") or "")
            for pk, pv in _props.items()
            if isinstance(pv, dict)
        }

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*([\s\S]*?)(?:</tool_call>|$)")
_FUNCTION_BLOCK_RE = re.compile(r"<function=([^>\n]+)>\s*([\s\S]*?)(?:</function>|$)")
_PARAM_BLOCK_RE = re.compile(r"<parameter=([^>\n]+)>([\s\S]*?)</parameter>")


def _coerce_qwen_param(tool_name: str, key: str, raw_val: str) -> Any:
    """Coerce Qwen3.5 XML parameter string using SLM tool schema types cleanly."""
    val = raw_val
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]
    trimmed = val.strip()
    expected = _SLM_PARAM_TYPES.get(tool_name, {}).get(key, "")

    if expected == "string":
        return trimmed
    if expected == "boolean":
        low = trimmed.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    if expected == "integer":
        try:
            return int(trimmed.translate(BN_TO_EN_DIGITS))
        except ValueError:
            pass
    if expected == "number":
        try:
            return float(trimmed.translate(BN_TO_EN_DIGITS))
        except ValueError:
            pass
    if expected in ("array", "object") or trimmed.startswith(("[", "{")):
        try:
            return json.loads(trimmed)
        except Exception:
            repaired = _repair_json_brackets(trimmed)
            try:
                return json.loads(repaired)
            except Exception:
                return trimmed

    # Generic fallback coercion when schema type unknown
    low = trimmed.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null":
        return None
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", trimmed):
        try:
            return float(trimmed) if "." in trimmed else int(trimmed)
        except ValueError:
            pass
    return trimmed


def parse_qwen_tool_calls(raw_reply: str) -> Dict[str, Any]:
    """Extract optional <think> reasoning, XML <tool_call> invocations, and natural Bengali text."""
    text = str(raw_reply or "").strip()
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        if tok in text:
            text = text.split(tok, 1)[0].strip()

    reasoning = ""
    if "<think>" in text and "</think>" in text:
        reasoning = text.split("</think>", 1)[0].split("<think>", 1)[-1].strip()
        text = text.split("</think>", 1)[1].strip()
    elif "</think>" in text:
        reasoning = text.split("</think>", 1)[0].strip()
        text = text.split("</think>", 1)[1].strip()
    elif "<think>" in text and "<tool_call>" not in text:
        reasoning = text.split("<think>", 1)[-1].strip()
        text = ""

    calls: List[Dict[str, Any]] = []
    for block in _TOOL_CALL_BLOCK_RE.findall(text):
        for fname_raw, fbody in _FUNCTION_BLOCK_RE.findall(block):
            fname = fname_raw.strip()
            if not fname:
                continue
            args: Dict[str, Any] = {}
            for pname_raw, pval_raw in _PARAM_BLOCK_RE.findall(fbody):
                pname = pname_raw.strip()
                if pname:
                    args[pname] = _coerce_qwen_param(fname, pname, pval_raw)
            calls.append({"tool": fname, "arguments": args})

    clean_text = _TOOL_CALL_BLOCK_RE.sub("", text).strip()
    if not calls and clean_text.lstrip().startswith("{"):
        legacy = parse_model_json_output(clean_text)
        if legacy:
            calls = legacy
            clean_text = ""

    return {
        "calls": calls,
        "clean_text": clean_text,
        "reasoning": reasoning,
    }


def _fmt_money(val: Any, sym: str = "৳") -> str:
    """Format numeric amounts cleanly with commas."""
    try:
        num = float(val or 0.0)
    except Exception:
        return f"{sym}0"
    if num.is_integer():
        return f"{sym}{int(num):,}"
    return f"{sym}{num:,.2f}"


def _fmt_qty(val: Any) -> str:
    """Format quantities neatly."""
    try:
        num = float(val or 0.0)
    except Exception:
        return "0"
    if num.is_integer():
        return f"{int(num):,}"
    return f"{num:,.2f}"


def _format_line_items_summary(
    items: Any,
    products: Optional[List[Dict[str, Any]]] = None,
    sym: str = "৳",
    max_items: int = 4,
    include_total: bool = True,
) -> tuple[List[str], Optional[float]]:
    """Format item list with qty, per-piece unit price (from arg/total/catalog), and line totals."""
    if not isinstance(items, list) or not items:
        return [], None
    prod_prices: Dict[str, float] = {}
    for p in products or []:
        if isinstance(p, dict) and p.get("name") and p.get("selling_price") is not None:
            sp = _to_float_or_none(p.get("selling_price"))
            if sp is not None and sp > 0:
                prod_prices[str(p["name"]).strip().lower()] = sp

    parts: List[str] = []
    est_sum = 0.0
    has_est = False
    for it in items[:max_items]:
        if not isinstance(it, dict):
            continue
        raw_p = it.get("product")
        pn = str((raw_p.get("name") if isinstance(raw_p, dict) else raw_p) or it.get("product_name") or "").strip()
        pq = _to_float_or_none(it.get("quantity"))
        up = _to_float_or_none(it.get("unit_price"))
        tp = _to_float_or_none(it.get("total_price"))
        is_default_rate = False
        if up is not None and up <= 0:
            up = None
        if tp is not None and tp <= 0:
            tp = None
        if tp is None and up is not None and pq is not None:
            tp = round(up * pq, 2)
        if up is None and tp is not None and pq is not None and pq > 0:
            up = round(tp / pq, 4)
        if up is None and tp is None and pn and pq is not None:
            cat_up = prod_prices.get(pn.lower())
            if cat_up is not None:
                up = cat_up
                tp = round(up * pq, 2)
                is_default_rate = True

        qty_s = _fmt_qty(pq) if pq is not None else ""
        base_s = f"{pn} × {qty_s}" if qty_s else pn
        price_bits: List[str] = []
        if up is not None and up > 0:
            rate_tag = " ডিফল্ট" if is_default_rate else ""
            price_bits.append(f"@ {_fmt_money(up, sym)}{rate_tag}")
        if include_total and tp is not None and tp > 0:
            price_bits.append(f"= {_fmt_money(tp, sym)}")
        if tp is not None and tp > 0:
            est_sum += tp
            has_est = True
        parts.append(f"{base_s} ({' '.join(price_bits)})" if price_bits else base_s)
    return parts, (round(est_sum, 2) if (has_est and len(items) <= max_items) else None)


def _summarize_sales_items(sales_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact invoice totals and product piece counts split by due vs cash/paid sales."""
    by_prod_all: Dict[str, Dict[str, float]] = {}
    by_prod_due: Dict[str, float] = {}
    by_prod_cash: Dict[str, float] = {}
    sum_gt = sum_paid = sum_due = total_qty = 0.0
    due_cnt = cash_cnt = 0
    due_qty = cash_qty = due_gt = cash_gt = 0.0
    dates_seen = set()

    for it in sales_rows:
        if not isinstance(it, dict):
            continue
        if it.get("sale_date"):
            dates_seen.add(str(it["sale_date"])[:10])
        gt = _to_float_or_none(it.get("grand_total")) or 0.0
        paid = _to_float_or_none(it.get("paid_amount")) or 0.0
        due = _to_float_or_none(it.get("due_amount")) or 0.0
        sum_gt += gt
        sum_paid += paid
        sum_due += due
        is_due = due > 0.01
        if is_due:
            due_cnt += 1
            due_gt += gt
        else:
            cash_cnt += 1
            cash_gt += gt

        for li in it.get("items") or []:
            if not isinstance(li, dict):
                continue
            pn = str((li.get("product") or {}).get("name") or li.get("product_name") or "").strip() or "পণ্য"
            lq = _to_float_or_none(li.get("quantity")) or 0.0
            ltp = _to_float_or_none(li.get("total_price")) or 0.0
            total_qty += lq
            slot = by_prod_all.setdefault(pn, {"quantity": 0.0, "amount": 0.0})
            slot["quantity"] = round(slot["quantity"] + lq, 4)
            slot["amount"] = round(slot["amount"] + ltp, 2)
            if is_due:
                due_qty += lq
                by_prod_due[pn] = round(by_prod_due.get(pn, 0.0) + lq, 4)
            else:
                cash_qty += lq
                by_prod_cash[pn] = round(by_prod_cash.get(pn, 0.0) + lq, 4)

    return {
        "count": len(sales_rows),
        "sum_grand_total": round(sum_gt, 2),
        "sum_paid_amount": round(sum_paid, 2),
        "sum_due_amount": round(sum_due, 2),
        "sum_quantity": round(total_qty, 4),
        "by_product": by_prod_all,
        "due_count": due_cnt,
        "due_quantity": round(due_qty, 4),
        "due_grand_total": round(due_gt, 2),
        "due_by_product": by_prod_due,
        "cash_count": cash_cnt,
        "cash_quantity": round(cash_qty, 4),
        "cash_grand_total": round(cash_gt, 2),
        "cash_by_product": by_prod_cash,
        "dates": sorted(dates_seen)[:10],
    }


def format_mcp_result_bn(
    tool: str,
    arguments: Dict[str, Any],
    mcp_res: Optional[Dict[str, Any]],
    mapping_notes: List[str],
) -> str:
    """Format Next Egg MCP responses into clean, natural Bengali text."""
    lines: List[str] = []
    if mapping_notes:
        lines.append("🔄 নাম মিলানো হয়েছে: " + ", ".join(mapping_notes))

    if tool == "reply":
        msg = str((arguments or {}).get("message") or "").strip()
        return msg or "জি, বলুন কীভাবে সাহায্য করতে পারি?"

    if tool == "clarify":
        q = str((arguments or {}).get("question") or "").strip()
        return q or "আরও কিছু তথ্য দিলে কাজটি করে দিতে পারব।"

    if not mcp_res:
        return "❌ সার্ভার থেকে কোনো রেসপন্স আসেনি।"

    if not mcp_res.get("ok") or mcp_res.get("is_error"):
        err = mcp_res.get("error") or "Unknown MCP error"
        data = mcp_res.get("data")
        lines.append(f"❌ সার্ভার এরর: {err}")
        if isinstance(data, dict) and data.get("candidates"):
            lines.append("সম্ভাব্য নাম/কোড:")
            for cand in data["candidates"][:8]:
                if isinstance(cand, dict):
                    code = cand.get("customer_code") or cand.get("supplier_code") or cand.get("product_code") or ""
                    code_txt = f" [{code}]" if code else ""
                    pg = cand.get("physical_page_number")
                    pg_txt = f" (পাতা #{pg})" if pg else ""
                    lines.append(
                        f"  • {cand.get('name', '—')}{code_txt}{pg_txt} — বাকি: {_fmt_money(cand.get('current_balance'))}"
                    )
        return "\n".join(lines)

    data = mcp_res.get("data") if isinstance(mcp_res.get("data"), dict) else {}
    already_exists = bool(mcp_res.get("already_exists") or data.get("already_exists"))
    sym = str(data.get("currency_symbol") or "৳")

    if tool == "add_cash_sale_remainder":
        cname = data.get("customer_name") or arguments.get("customer") or "নগদ বিক্রি"
        tdate = data.get("date") or arguments.get("date") or "আজ"
        if data.get("dry_run"):
            lines.append(f"🔎 ড্রাই-রান প্রিভিউ ({cname} · {tdate}):")
            for it in data.get("new_items_to_add") or []:
                if isinstance(it, dict):
                    pname = it.get("product_name") or it.get("product") or "—"
                    lines.append(
                        f"  • যোগ হবে: {pname} {_fmt_qty(it.get('quantity'))} পিস = {_fmt_money(it.get('total_price'), sym)}"
                    )
            lines.append(f"মোট নতুন নগদ বিক্রি: {_fmt_money(data.get('new_sale_grand_total'), sym)} (এখনো সেভ হয়নি)")
            return "\n".join(lines)
        sale = data.get("sale") or {}
        lines.append(f"✅ দৈনিক নগদ বিক্রি সেভ হয়েছে (#{sale.get('invoice_no', '—')} — {cname}, তারিখ: {tdate}):")
        added = data.get("new_items_added") or []
        for it in added:
            if isinstance(it, dict):
                pname = it.get("product_name") or it.get("product") or "—"
                lines.append(
                    f"  • {pname}: {_fmt_qty(it.get('quantity'))} পিস = {_fmt_money(it.get('total_price'), sym)}"
                )
        lines.append(
            f"  মোট: {_fmt_money(sale.get('grand_total'), sym)} | "
            f"জমা: {_fmt_money(sale.get('paid_amount'), sym)} | "
            f"বাকি: {_fmt_money(sale.get('due_amount'), sym)}"
        )
        return "\n".join(lines)

    if tool == "get_customer_snapshot":
        cust = data.get("customer") or {}
        cname = cust.get("name") or arguments.get("customer") or "কাস্টমার"
        code = cust.get("customer_code")
        code_txt = f" [{code}]" if code else ""
        pg = cust.get("physical_page_number")
        pg_txt = f" [পাতা #{pg}]" if pg else ""
        lines.append(f"📖 কাস্টমার হিসাব — {cname}{code_txt}{pg_txt} ({data.get('date', 'আজ')}):")
        lines.append(f"  • বর্তমান বাকি: {_fmt_money(cust.get('current_balance'), sym)}")
        for s in (data.get("date_sales") or [])[:5]:
            if isinstance(s, dict):
                lines.append(
                    f"  • বিক্রি #{s.get('invoice_no', '—')}: মোট {_fmt_money(s.get('grand_total'), sym)}, "
                    f"জমা {_fmt_money(s.get('paid_amount'), sym)}, বাকি {_fmt_money(s.get('due_amount'), sym)}"
                )
        for c in (data.get("date_collections") or [])[:5]:
            if isinstance(c, dict):
                lines.append(
                    f"  • কালেকশন #{c.get('collection_no', '—')}: {_fmt_money(c.get('amount'), sym)} ({c.get('payment_method', 'cash')})"
                )
        return "\n".join(lines)

    if tool == "get_collection_cash_out_status":
        sm = data.get("summary") or {}
        lines.append(f"💵 কালেকশন বনাম ক্যাশ আউট স্ট্যাটাস ({data.get('date', 'আজ')}):")
        lines.append(
            f"  • মোট কালেকশন: {_fmt_money(sm.get('total_collected'), sym)} | "
            f"ক্যাশ আউট: {_fmt_money(sm.get('total_cashed_out_from_collections'), sym)} | "
            f"বাকি আছে: {_fmt_money(sm.get('total_pending_cash_out'), sym)}"
        )
        for grp_lbl, key in (("⏳ এখনো ক্যাশ আউট হয়নি", "not_cashed_out"), ("🟡 আংশিক ক্যাশ আউট", "partially_cashed_out"), ("✅ সম্পূর্ণ ক্যাশ আউট", "cashed_out")):
            rows = data.get(key) or []
            if rows:
                lines.append(f"\n{grp_lbl}:")
                for r in rows[:10]:
                    lines.append(
                        f"  • {r.get('customer_name', '—')}: আদায় {_fmt_money(r.get('collected_amount'), sym)}, "
                        f"ক্যাশ আউট {_fmt_money(r.get('cashed_out_amount'), sym)}, বাকি {_fmt_money(r.get('pending_amount'), sym)}"
                    )
        return "\n".join(lines)

    if tool == "get_daily_summary":
        tdate = data.get("date") or "আজ"
        lines.append(f"📊 দৈনিক সারাংশ ({tdate}):")
        if isinstance(data.get("sales"), dict):
            sl = data["sales"]
            lines.append(
                f"  • বিক্রি ({sl.get('count', 0)}টি): মোট {_fmt_money(sl.get('grand_total'), sym)} "
                f"(জমা {_fmt_money(sl.get('paid_amount'), sym)}, বাকি {_fmt_money(sl.get('due_amount'), sym)})"
            )
        if isinstance(data.get("collections"), dict):
            cl = data["collections"]
            lines.append(f"  • কালেকশন ({cl.get('count', 0)}টি): {_fmt_money(cl.get('total_amount'), sym)}")
        if isinstance(data.get("expenses"), dict):
            ex = data["expenses"]
            lines.append(f"  • খরচ ({ex.get('count', 0)}টি): {_fmt_money(ex.get('total_amount'), sym)}")
        if isinstance(data.get("cash_outs"), dict):
            co = data["cash_outs"]
            lines.append(f"  • ক্যাশ আউট ({co.get('count', 0)}টি): {_fmt_money(co.get('total_amount'), sym)}")
        if isinstance(data.get("cash_book"), dict):
            cb = data["cash_book"]
            lines.append(f"  • হাতে নগদ (Cash in Hand): {_fmt_money(cb.get('cash_in_hand'), sym)}")
        return "\n".join(lines)

    if tool == "get_business_context":
        cb = data.get("cash_book") if isinstance(data.get("cash_book"), dict) else {}
        lines.append(f"📅 আজকের তারিখ: {data.get('today_date', '—')} (গতকাল: {data.get('yesterday_date', '—')})")
        if cb.get("cash_in_hand") is not None:
            lines.append(f"  • হাতে নগদ: {_fmt_money(cb.get('cash_in_hand'), sym)}")
        return "\n".join(lines)

    if tool == "reconcile_daily_cash":
        ready = bool(data.get("ready_to_commit"))
        tdate = data.get("target_date") or "আজ"
        if ready:
            lines.append(f"✅ ড্রাই-রান সফল ({tdate}) — সেভ করার জন্য প্রস্তুত!")
        else:
            lines.append(f"⚠️ কিছু তথ্য মেলেনি / যাচাই প্রয়োজন ({tdate}) — এখনো সেভ করা হয়নি।")

        for err in data.get("errors") or []:
            lines.append(f"  ❌ ত্রুটি ({err.get('section', '')}): {err.get('message') or err}")
        for amb in data.get("ambiguities") or []:
            lines.append(f"  ⚠️ একাধিক মিল ({amb.get('section', '')}): {amb.get('message') or amb}")
            for cand in (amb.get("candidates") or [])[:5]:
                if isinstance(cand, dict):
                    pg = cand.get("physical_page_number")
                    lines.append(
                        f"     - {cand.get('name', '—')}" + (f" (পাতা #{pg})" if pg else "")
                    )

        rp = data.get("resolved_preview") or {}
        if rp.get("sales"):
            lines.append("\nবিক্রি (Sales):")
            for s in rp["sales"]:
                cname = s.get("customer_name") or s.get("customer") or "—"
                pg = s.get("physical_page_number")
                pg_txt = f" [পাতা #{pg}]" if pg else ""
                item_parts = []
                for it in s.get("items") or []:
                    pname = it.get("product_name") or it.get("product") or "—"
                    qty_num = float(it.get("quantity") or 0.0)
                    up_num = float(it.get("unit_price") or 0.0)
                    disc_num = float(it.get("discount") or 0.0)
                    lt_raw = it.get("total_price") if it.get("total_price") is not None else it.get("line_total")
                    lt_num = float(lt_raw) if lt_raw is not None else max(0.0, qty_num * up_num - disc_num)
                    if up_num <= 0.0 and qty_num > 0.0:
                        up_num = lt_num / qty_num
                    item_parts.append(
                        f"{pname} {_fmt_qty(qty_num)} পিস @ {_fmt_money(up_num, sym)} = {_fmt_money(lt_num, sym)}"
                    )
                lines.append(
                    f"  • {cname}{pg_txt}: {'; '.join(item_parts)}\n"
                    f"    মোট: {_fmt_money(s.get('grand_total'), sym)} | "
                    f"জমা: {_fmt_money(s.get('paid_amount'), sym)} | "
                    f"বাকি: {_fmt_money(s.get('due_amount'), sym)}"
                )

        if rp.get("collections"):
            lines.append("\nবাকি আদায় (Collections):")
            for c in rp["collections"]:
                lines.append(
                    f"  • {c.get('customer_name', '—')}: {_fmt_money(c.get('amount'), sym)} ({c.get('payment_method', 'cash')})"
                )
        if rp.get("expenses"):
            lines.append("\nখরচ (Expenses):")
            for e in rp["expenses"]:
                desc = e.get("description") or ""
                lines.append(
                    f"  • {e.get('category_name') or e.get('category', '—')}"
                    + (f" ({desc})" if desc else "")
                    + f": {_fmt_money(e.get('amount'), sym)}"
                )
        if rp.get("cash_outs"):
            lines.append("\nক্যাশ আউট (Cash Out):")
            for co in rp["cash_outs"]:
                lines.append(f"  • {co.get('reason', '—')}: {_fmt_money(co.get('amount'), sym)}")

        existing_cb = data.get("existing_cash_book") or {}
        lines.append(
            f"\nক্যাশ হিসাব: আগের ক্যাশ {_fmt_money(existing_cb.get('cash_in_hand'), sym)} → "
            f"এন্ট্রির পর হবে {_fmt_money(data.get('projected_cash_in_hand'), sym)}"
        )
        if data.get("physical_cash_in_hand") is not None:
            status = data.get("reconciliation_status")
            diff = data.get("difference")
            status_bn = {
                "EXACT_MATCH": "ক্যাশ হুবহু মিলেছে ✅",
                "CASH_SURPLUS": f"ক্যাশ বেশি (+{_fmt_money(abs(diff or 0), sym)})",
                "CASH_SHORTAGE": f"ক্যাশ কম (-{_fmt_money(abs(diff or 0), sym)})",
            }.get(status, str(status))
            lines.append(f"গণনাকৃত ক্যাশ: {_fmt_money(data.get('physical_cash_in_hand'), sym)} — {status_bn}")
        return "\n".join(lines)

    if tool == "commit_daily_batch":
        replay = bool(data.get("idempotent_replay"))
        lines.append(
            "ℹ️ এই এন্ট্রি আগেই সেভ করা ছিল:"
            if replay
            else "🎉 সফলভাবে Next Egg-এ সেভ হয়েছে!"
        )
        counts = data.get("created_counts") or {}
        lines.append(
            f"  • সেভকৃত: বিক্রি {counts.get('sales', 0)}, কালেকশন {counts.get('collections', 0)}, "
            f"খরচ {counts.get('expenses', 0)}, ক্যাশ আউট {counts.get('cash_outs', 0)}"
        )
        created = data.get("created") or {}
        for s in created.get("sales") or []:
            lines.append(
                f"  • ইনভয়েস #{s.get('invoice_no', '—')}: মোট {_fmt_money(s.get('grand_total'), sym)}, "
                f"জমা {_fmt_money(s.get('paid_amount'), sym)}, বাকি {_fmt_money(s.get('due_amount'), sym)}"
            )
        for c in created.get("collections") or []:
            lines.append(f"  • কালেকশন #{c.get('collection_no', '—')}: {_fmt_money(c.get('amount'), sym)}")
        final_cb = data.get("final_cash_book") or {}
        lines.append(f"বর্তমান হাতে ক্যাশ: {_fmt_money(final_cb.get('cash_in_hand'), sym)}")
        return "\n".join(lines)

    if tool == "create_customer":
        c = data.get("customer") or data
        pg = c.get("physical_page_number")
        pg_txt = f", পাতা #{pg}" if pg else ""
        prefix = "ℹ️ কাস্টমার আগে থেকেই আছে (নতুন তৈরি হয়নি)" if already_exists else "✅ নতুন কাস্টমার যুক্ত হয়েছে"
        return (
            f"{prefix}: {c.get('name', '—')} "
            f"(কোড: {c.get('customer_code', '—')}{pg_txt})"
        )

    if tool == "update_customer":
        c = data.get("customer") or data
        pg = c.get("physical_page_number")
        return (
            f"✅ কাস্টমার আপডেট হয়েছে: {c.get('name', '—')} "
            + (f"(পাতা #{pg})" if pg else f"(কোড: {c.get('customer_code', '—')})")
        )

    if tool == "create_product":
        p = data.get("product") or data
        prefix = "ℹ️ প্রোডাক্ট আগে থেকেই আছে (নতুন তৈরি হয়নি)" if already_exists else "✅ নতুন প্রোডাক্ট যুক্ত হয়েছে"
        return (
            f"{prefix}: {p.get('name', '—')} "
            f"(কোড: {p.get('product_code', '—')}, একক: {p.get('unit', 'pcs')}, "
            f"দাম: {_fmt_money(p.get('selling_price'), sym)}, স্টক: {_fmt_qty(p.get('current_stock'))})"
        )

    if tool == "create_supplier":
        sup = data.get("supplier") or data
        prefix = "ℹ️ সাপ্লায়ার আগে থেকেই আছে (নতুন তৈরি হয়নি)" if already_exists else "✅ নতুন সাপ্লায়ার যুক্ত হয়েছে"
        return (
            f"{prefix}: {sup.get('name', '—')} "
            f"(কোড: {sup.get('supplier_code', '—')})"
        )

    if tool == "create_purchase":
        po = data.get("purchase") or data
        return (
            f"✅ ক্রয় সেভ হয়েছে (#{po.get('purchase_no', '—')} — {po.get('supplier_name', '—')}):\n"
            f"  মোট {_fmt_money(po.get('grand_total'), sym)} | "
            f"জমা {_fmt_money(po.get('paid_amount'), sym)} | "
            f"বাকি {_fmt_money(po.get('due_amount'), sym)}"
        )

    if tool == "create_supplier_payment":
        sp = data.get("payment") or data.get("supplier_payment") or data
        pno = sp.get("payment_no") or data.get("payment_no") or "—"
        sname = sp.get("supplier_name") or arguments.get("supplier") or "সাপ্লায়ার"
        amt = sp.get("amount") if sp.get("amount") is not None else arguments.get("amount")
        pm = sp.get("payment_method") or arguments.get("payment_method") or "cash"
        extra_parts: List[str] = []
        if data.get("_post_supplier_balance") is not None:
            extra_parts.append(f"নতুন বাকি: {_fmt_money(data.get('_post_supplier_balance'), sym)}")
        if data.get("_post_cash_in_hand") is not None:
            extra_parts.append(f"হাতে নগদ: {_fmt_money(data.get('_post_cash_in_hand'), sym)}")
        extra_txt = (" | " + " | ".join(extra_parts)) if extra_parts else ""
        return (
            f"✅ সাপ্লায়ার পেমেন্ট সেভ হয়েছে (#{pno} — {sname}): "
            f"{_fmt_money(amt, sym)} ({pm}){extra_txt}"
        )

    if tool == "create_sale":
        s = data.get("sale") or data
        post_bal = data.get("_post_customer_balance")
        bal_txt = f" | কাস্টমারের মোট বাকি: {_fmt_money(post_bal, sym)}" if post_bal is not None else ""
        sale_items = s.get("items") or arguments.get("items") or []
        item_parts, _ = _format_line_items_summary(sale_items, sym=sym, include_total=True)
        item_line = f"\n  আইটেম: {', '.join(item_parts)}" if item_parts else ""
        return (
            f"✅ বিক্রি সেভ হয়েছে (#{s.get('invoice_no', '—')} — {s.get('customer_name', '—')}):{item_line}\n"
            f"  মোট {_fmt_money(s.get('grand_total'), sym)} | "
            f"জমা {_fmt_money(s.get('paid_amount'), sym)} | "
            f"বাকি {_fmt_money(s.get('due_amount'), sym)}{bal_txt}"
        )

    if tool == "reconcile_customer_daily_sales":
        if data.get("needs_clarify"):
            return ""
        cname = data.get("customer_name") or arguments.get("customer") or "—"
        ccode = data.get("customer_code") or ""
        cust_tag = f"{cname} [{ccode}]" if ccode else cname
        if data.get("already_reconciled"):
            return (
                f"ℹ️ {cust_tag}-এর আজকের ({data.get('target_date', 'আজ')}) হিসাব ইতিমধ্যেই মিলানো আছে:\n"
                f"  আগের এন্ট্রি: {_fmt_qty(data.get('existing_total_quantity'))} পিস | "
                f"{_fmt_money(data.get('existing_total_amount'), sym)} — নতুন ইনভয়েস যোগ করার দরকার নেই।"
            )
        sale = data.get("sale") or {}
        inv_no = sale.get("invoice_no") or "—"
        lines.append(
            f"✅ আজকের হিসাব মিলিয়ে নতুন বিক্রি সেভ হয়েছে (#{inv_no} — {cust_tag}, তারিখ {data.get('target_date', 'আজ')}):"
        )
        ex_invs = data.get("existing_invoices") or []
        if ex_invs:
            ex_parts = [f"#{inv.get('invoice_no', '—')} ({_fmt_qty(inv.get('quantity_total'))} পিস, {_fmt_money(inv.get('grand_total'), sym)})" for inv in ex_invs[:5]]
            lines.append(
                f"  • আজকের আগের ইনভয়েস বাদ দেওয়া হয়েছে: {', '.join(ex_parts)} "
                f"[মোট {_fmt_qty(data.get('existing_total_quantity'))} পিস / {_fmt_money(data.get('existing_total_amount'), sym)}]"
            )
        lines.append("  • নতুন ইনভয়েসের আইটেম:")
        for it in data.get("delta_items") or []:
            tag = " (বাকি অংশ)" if it.get("is_remainder") else ""
            lines.append(
                f"    - {it.get('product', '—')}{tag}: {_fmt_qty(it.get('quantity'))} পিস — {_fmt_money(it.get('total_price'), sym)}"
            )
        lines.append(
            f"  • নতুন ইনভয়েস মোট: {_fmt_qty(data.get('delta_total_quantity'))} পিস | "
            f"বিল {_fmt_money(sale.get('grand_total', data.get('delta_total_amount')), sym)} | "
            f"জমা {_fmt_money(sale.get('paid_amount'), sym)} | "
            f"বাকি {_fmt_money(sale.get('due_amount'), sym)}"
        )
        lines.append(
            f"  • সারাদিনের সম্মিলিত মোট (আগের + নতুন): "
            f"{_fmt_qty(data.get('combined_total_quantity'))} পিস | "
            f"{_fmt_money(data.get('combined_total_amount'), sym)}"
        )
        return "\n".join(lines)

    if tool == "create_collection":
        c = data.get("collection") or data
        extras = []
        if data.get("_post_customer_balance") is not None:
            extras.append(f"নতুন বাকি: {_fmt_money(data.get('_post_customer_balance'), sym)}")
        if data.get("_post_cash_in_hand") is not None:
            extras.append(f"হাতে নগদ: {_fmt_money(data.get('_post_cash_in_hand'), sym)}")
        extra_txt = (" | " + " | ".join(extras)) if extras else ""
        return (
            f"✅ কালেকশন সেভ হয়েছে (#{c.get('collection_no', '—')} — {c.get('customer_name', '—')}): "
            f"{_fmt_money(c.get('amount'), sym)} ({c.get('payment_method', 'cash')}){extra_txt}"
        )

    if tool == "create_expense":
        e = data.get("expense") or data
        return (
            f"✅ খরচ সেভ হয়েছে: {_fmt_money(e.get('amount'), sym)}"
            + (f" ({e.get('description')})" if e.get("description") else "")
        )

    if tool == "create_cash_out":
        co = data.get("cash_out") or data
        return f"✅ ক্যাশ আউট সেভ হয়েছে: {_fmt_money(co.get('amount'), sym)} ({co.get('reason') or '—'})"

    if tool == "list_sales":
        items = data.get("items") or []
        total = data.get("total", len(items))
        if not items:
            return "কোনো বিক্রির ইনভয়েস পাওয়া যায়নি।"
        show_n = min(30, len(items))
        stats = _summarize_sales_items(items)
        lines.append(
            f"বিক্রির তালিকা (মোট {total} টি, প্রদর্শিত {show_n} টি | "
            f"মোট বিল {_fmt_money(stats['sum_grand_total'], sym)}, "
            f"জমা {_fmt_money(stats['sum_paid_amount'], sym)}, "
            f"বাকি {_fmt_money(stats['sum_due_amount'], sym)}):"
        )
        if stats["sum_quantity"] > 0:
            prod_txt = ", ".join(
                f"{pn} {_fmt_qty(pv['quantity'])}" for pn, pv in stats["by_product"].items()
            )
            lines.append(f"📦 মোট পরিমাণ: {_fmt_qty(stats['sum_quantity'])} পিস ({prod_txt})")
            if stats["due_count"] > 0:
                d_txt = ", ".join(f"{pn} {_fmt_qty(q)}" for pn, q in stats["due_by_product"].items())
                lines.append(
                    f"  • বাকি বিক্রি ({stats['due_count']}টি): {_fmt_qty(stats['due_quantity'])} পিস ({d_txt}) — "
                    f"মোট {_fmt_money(stats['due_grand_total'], sym)} (বাকি {_fmt_money(stats['sum_due_amount'], sym)})"
                )
            if stats["cash_count"] > 0:
                c_txt = ", ".join(f"{pn} {_fmt_qty(q)}" for pn, q in stats["cash_by_product"].items())
                lines.append(
                    f"  • নগদ/পরিশোধিত ({stats['cash_count']}টি): {_fmt_qty(stats['cash_quantity'])} পিস ({c_txt}) — "
                    f"{_fmt_money(stats['cash_grand_total'], sym)}"
                )
        for s in items[:show_n]:
            dt = str(s.get("sale_date") or "")[:10]
            item_desc = ""
            item_parts, _ = _format_line_items_summary(s.get("items"), sym=sym, include_total=False)
            if item_parts:
                item_desc = f" [{', '.join(item_parts)}]"
            lines.append(
                f"  • [{dt}] #{s.get('invoice_no', '—')} — {s.get('customer_name', '—')}{item_desc}: "
                f"মোট {_fmt_money(s.get('grand_total'), sym)}, "
                f"জমা {_fmt_money(s.get('paid_amount'), sym)}, "
                f"বাকি {_fmt_money(s.get('due_amount'), sym)}"
            )
        return "\n".join(lines)

    if tool == "list_collections":
        items = data.get("items") or []
        if not items:
            return "কোনো কালেকশন পাওয়া যায়নি।"
        show_n = min(30, len(items))
        sum_col = sum((_to_float_or_none(c.get("amount")) or 0.0) for c in items[:show_n])
        lines.append(
            f"কালেকশন তালিকা (মোট {data.get('total', len(items))} টি, প্রদর্শিত {show_n} টি | মোট {_fmt_money(sum_col, sym)}):"
        )
        for c in items[:show_n]:
            dt = str(c.get("collection_date") or "")[:10]
            lines.append(
                f"  • [{dt}] #{c.get('collection_no', '—')} — {c.get('customer_name', '—')}: "
                f"{_fmt_money(c.get('amount'), sym)} ({c.get('payment_method', 'cash')})"
            )
        return "\n".join(lines)

    if tool == "list_expenses":
        items = data.get("items") or []
        if not items:
            return "কোনো খরচের এন্ট্রি পাওয়া যায়নি।"
        lines.append(f"খরচের তালিকা (মোট {data.get('total', len(items))} টি):")
        for e in items[:8]:
            dt = str(e.get("expense_date") or "")[:10]
            cat = e.get("category_name") or (e.get("category") or {}).get("name") or "খরচ"
            desc = f" — {e.get('description')}" if e.get("description") else ""
            lines.append(f"  • [{dt}] {cat}{desc}: {_fmt_money(e.get('amount'), sym)}")
        return "\n".join(lines)

    if tool == "list_cash_outs":
        items = data.get("items") or []
        if not items:
            return "কোনো ক্যাশ আউট পাওয়া যায়নি।"
        lines.append(f"ক্যাশ আউট তালিকা (মোট {data.get('total', len(items))} টি):")
        for co in items[:8]:
            dt = str(co.get("cash_out_date") or "")[:10]
            lines.append(f"  • [{dt}] {co.get('reason', '—')}: {_fmt_money(co.get('amount'), sym)}")
        return "\n".join(lines)

    if tool == "list_expense_categories":
        items = data.get("items") or []
        names = [c.get("name", "—") for c in items if isinstance(c, dict)]
        return "খরচের ক্যাটাগরিগুলো:\n  • " + "\n  • ".join(names) if names else "কোনো ক্যাটাগরি নেই।"

    if tool == "get_cash_book":
        lines.append(f"📒 ক্যাশবুক ({data.get('date', 'আজ')}):")
        lines.append(f"  • আগের ব্যালেন্স: {_fmt_money(data.get('previous_balance'), sym)}")
        lines.append(f"  • আজকের নগদ প্রাপ্তি: {_fmt_money(data.get('today_cash_received'), sym)}")
        lines.append(f"  • আজকের নগদ খরচ: {_fmt_money(data.get('today_cash_expense'), sym)}")
        lines.append(f"  • আজকের ক্যাশ আউট: {_fmt_money(data.get('today_cash_out'), sym)}")
        lines.append(f"  • বর্তমান হাতে ক্যাশ: {_fmt_money(data.get('cash_in_hand'), sym)}")
        stock = data.get("stock_summary") or []
        if stock:
            lines.append("\nস্টক সারাংশ:")
            for st in stock[:8]:
                lines.append(
                    f"  • {st.get('product_name', '—')}: নগদ বিক্রি {_fmt_qty(st.get('cash_sales'))}, "
                    f"বাকি বিক্রি {_fmt_qty(st.get('due_sales'))}, হাতে স্টক {_fmt_qty(st.get('closing_stock'))}"
                )
        return "\n".join(lines)

    if tool == "search_customers":
        items = _prioritize_real_items(data.get("items") or [])
        lines.append(f"কাস্টমার তালিকা (মোট {data.get('total', len(items))} জন):")
        for c in items[:15]:
            code = c.get("customer_code")
            code_txt = f" [{code}]" if code else ""
            pg = c.get("physical_page_number")
            pg_txt = f" [পাতা #{pg}]" if pg else ""
            lines.append(f"  • {c.get('name', '—')}{code_txt}{pg_txt} — বাকি: {_fmt_money(c.get('current_balance'), sym)}")
        if not items:
            lines.append("  (কোনো কাস্টমার পাওয়া যায়নি)")
        return "\n".join(lines)

    if tool == "search_products":
        items = _prioritize_real_items(data.get("items") or [])
        lines.append(f"প্রোডাক্ট তালিকা (মোট {data.get('total', len(items))} টি):")
        for p in items[:15]:
            lines.append(
                f"  • {p.get('name', '—')} — দাম: {_fmt_money(p.get('selling_price'), sym)}, "
                f"স্টক: {_fmt_qty(p.get('current_stock'))} {p.get('unit', '')}"
            )
        if not items:
            lines.append("  (কোনো প্রোডাক্ট পাওয়া যায়নি)")
        return "\n".join(lines)

    if tool == "get_customer_dues_summary":
        return (
            f"বাকি আছে এমন কাস্টমার: {data.get('total_customers_with_due', 0)} জন\n"
            f"সর্বমোট বকেয়া: {_fmt_money(data.get('total_due_amount'), sym)}"
        )

    if tool == "get_customer_ledger":
        cust = data.get("customer") or {}
        cname = cust.get("name") or arguments.get("customer") or "কাস্টমার"
        pg = cust.get("physical_page_number")
        pg_txt = f" [পাতা #{pg}]" if pg else ""
        bal = cust.get("current_balance")
        lines.append(f"📖 কাস্টমার লেজার — {cname}{pg_txt}:")
        if bal is not None:
            lines.append(f"  • বর্তমান বাকি: {_fmt_money(bal, sym)}")
        txs = data.get("transactions") or data.get("items") or []
        for tx in txs[:8]:
            if isinstance(tx, dict):
                tdate = str(tx.get("date") or tx.get("created_at") or "")[:10]
                desc = tx.get("description") or tx.get("type") or tx.get("reference") or "লেনদেন"
                amt = tx.get("amount") or tx.get("grand_total") or tx.get("debit") or tx.get("credit") or 0
                lines.append(f"  • [{tdate}] {desc}: {_fmt_money(amt, sym)}")
        return "\n".join(lines)

    if tool == "get_daily_cash_report":
        tdate = data.get("target_date") or data.get("start_date") or "আজ"
        lines.append(f"💵 দৈনিক ক্যাশ রিপোর্ট ({tdate}):")
        lines.append(
            f"  • মোট নগদ প্রাপ্তি: {_fmt_money(data.get('total_cash_in'), sym)} "
            f"(নগদ বিক্রি {_fmt_money(data.get('cash_sales_amount'), sym)}, "
            f"কালেকশন {_fmt_money(data.get('customer_collections_amount'), sym)})"
        )
        lines.append(
            f"  • মোট প্রদান: {_fmt_money(data.get('total_cash_out'), sym)} "
            f"(ক্যাশ আউট {_fmt_money(data.get('cash_out_amount'), sym)}, "
            f"খরচ {_fmt_money(data.get('expenses_amount'), sym)})"
        )
        lines.append(f"  • বর্তমান হাতে নগদ (Remaining Cash): {_fmt_money(data.get('remaining_cash'), sym)}")
        bd = data.get("breakdown") if isinstance(data.get("breakdown"), dict) else {}
        cols = bd.get("customer_collections") or []
        exps = bd.get("expenses") or []
        if cols:
            lines.append("  • কালেকশনসমূহ: " + ", ".join(
                f"{c.get('customer_name', '—')} ({_fmt_money(c.get('amount'), sym)})" for c in cols[:8] if isinstance(c, dict)
            ))
        if exps:
            lines.append("  • খরচসমূহ: " + ", ".join(
                f"{e.get('category_name', 'খরচ')} ({_fmt_money(e.get('amount'), sym)})" for e in exps[:8] if isinstance(e, dict)
            ))
        return "\n".join(lines)

    if tool == "get_daily_stock_report":
        prod = data.get("product") if isinstance(data.get("product"), dict) else {}
        pname = prod.get("name") or arguments.get("product") or "পণ্য"
        unit = prod.get("unit") or "pcs"
        tdate = data.get("target_date") or "আজ"
        lines.append(f"📦 দৈনিক স্টক রিপোর্ট — {pname} ({tdate}):")
        lines.append(f"  • প্রারম্ভিক স্টক: {_fmt_qty(data.get('opening_stock'))} {unit}")
        lines.append(f"  • ক্রয়: {_fmt_qty(data.get('purchases'))} {unit}")
        lines.append(
            f"  • মোট বিক্রি: {_fmt_qty(data.get('sales'))} {unit} "
            f"(নগদ {_fmt_qty(data.get('cash_sales'))}, বাকি {_fmt_qty(data.get('due_sales'))})"
        )
        if float(data.get("customer_sales") or 0) > 0 and isinstance(data.get("configured_customer"), dict):
            lines.append(
                f"  • {data['configured_customer'].get('name', 'কাস্টমার')} বিক্রি: {_fmt_qty(data.get('customer_sales'))} {unit}"
            )
        lines.append(f"  • অবশিষ্ট স্টক: {_fmt_qty(data.get('remaining_stock'))} {unit}")
        return "\n".join(lines)

    if tool in (
        "get_dashboard_overview",
        "get_sales_report",
        "get_expense_report",
        "get_collection_report",
        "get_cash_out_report",
        "get_farm_report",
    ):
        lines.append(f"📊 রিপোর্ট ({tool}):")
        for k, v in data.items():
            if isinstance(v, (int, float, str)) and len(str(v)) < 80:
                lines.append(f"  • {k}: {v}")
        if len(lines) == 1:
            lines.append("ডাটা পাওয়া গেছে। বিস্তারিত নিচের টেকনিক্যাল তথ্যে দেখুন।")
        return "\n".join(lines)

    if isinstance(data, dict):
        # Clean concise summary for remaining supplier/purchase/return/farm tools
        for subkey in ("supplier", "purchase", "sale_return", "product_return", "farm", "production", "delivery", "supplier_payment", "category"):
            if isinstance(data.get(subkey), dict):
                obj = data[subkey]
                label = obj.get("name") or obj.get("purchase_no") or obj.get("return_no") or obj.get("payment_no") or obj.get("id") or subkey
                return f"✅ {tool} সম্পন্ন হয়েছে ({label})।"
        if isinstance(data.get("items"), list):
            items = data["items"]
            if not items:
                return "কোনো তথ্য পাওয়া যায়নি।"
            lines.append(f"মোট {data.get('total', len(items))} টি তথ্য পাওয়া গেছে:")
            for it in items[:8]:
                if isinstance(it, dict):
                    label = it.get("name") or it.get("purchase_no") or it.get("return_no") or it.get("payment_no") or it.get("destination") or it.get("id")
                    amt = it.get("grand_total") or it.get("amount") or it.get("current_balance") or it.get("tray_quantity")
                    lines.append(f"  • {label}" + (f": {amt}" if amt is not None else ""))
            return "\n".join(lines)

    return f"✅ {tool} সম্পন্ন হয়েছে।"


def _compact_tool_result(tool_name: str, mcp_res: Dict[str, Any]) -> str:
    """Serialize compact MCP tool output matching the [TOOL_RESULT] ReAct observation format."""
    if not mcp_res.get("ok") or mcp_res.get("is_error"):
        err_payload: Dict[str, Any] = {
            "ok": False,
            "error": str(mcp_res.get("error") or "Unknown MCP error")[:260],
        }
        err_data = mcp_res.get("data")
        if isinstance(err_data, dict) and err_data.get("candidates"):
            err_payload["candidates"] = [
                {
                    k: cand.get(k)
                    for k in ("customer_code", "supplier_code", "product_code", "name", "physical_page_number", "current_balance")
                    if cand.get(k) is not None
                }
                for cand in (err_data.get("candidates") or [])[:5]
                if isinstance(cand, dict)
            ]
        return json.dumps(err_payload, ensure_ascii=False, default=str)

    data = mcp_res.get("data")
    compact: Any = data
    if isinstance(data, dict):
        if tool_name == "get_cash_book":
            compact = {
                k: data.get(k)
                for k in (
                    "date", "previous_balance", "today_cash_received",
                    "today_cash_expense", "today_cash_out",
                    "total_purchase_paid", "total_supplier_paid",
                    "cash_in_hand", "closing_cash_balance",
                )
                if k in data
            }
        elif tool_name == "get_daily_cash_report":
            compact = {
                k: data.get(k)
                for k in (
                    "target_date", "cash_sales_amount", "customer_collections_amount",
                    "total_cash_in", "cash_out_amount", "expenses_amount",
                    "total_cash_out", "remaining_cash",
                )
                if k in data
            }
        elif tool_name == "get_business_context":
            cb = data.get("cash_book") if isinstance(data.get("cash_book"), dict) else {}
            compact = {
                "today_date": data.get("today_date"),
                "yesterday_date": data.get("yesterday_date"),
                "cash_in_hand": cb.get("cash_in_hand"),
                "products": [
                    str(p.get("name") or "").strip()
                    for p in (data.get("products") or [])[:15]
                    if isinstance(p, dict) and p.get("name")
                ],
                "expense_categories": [
                    str(c.get("name") or "").strip()
                    for c in (data.get("expense_categories") or [])[:15]
                    if isinstance(c, dict) and c.get("name")
                ],
            }
        elif tool_name == "get_collection_report":
            # Exclude backend daily_breakdown (known 4x SQL join inflation on live server)
            # and keep accurate top-level aggregates.
            compact = {
                k: data.get(k)
                for k in (
                    "today_amount", "yesterday_amount",
                    "this_week_amount", "this_month_amount",
                    "total_collections_count", "total_collected_amount",
                )
                if k in data
            }
            compact["note"] = "Use list_collections with start_date/end_date for individual customer collections."
        elif isinstance(data.get("customer"), dict) and "transactions" in data:
            c_obj = data["customer"]
            compact = {
                "customer": {
                    k: c_obj.get(k)
                    for k in ("id", "customer_code", "name", "physical_page_number", "current_balance", "opening_balance")
                    if k in c_obj
                },
                "transactions": [
                    {
                        k: tx.get(k)
                        for k in ("date", "voucher_no", "type", "debit", "credit", "running_balance")
                        if k in tx
                    }
                    for tx in (data.get("transactions") or [])[:4]
                    if isinstance(tx, dict)
                ],
            }
        elif isinstance(data.get("supplier"), dict) and "transactions" in data:
            s_obj = data["supplier"]
            compact = {
                "supplier": {
                    k: s_obj.get(k)
                    for k in ("id", "supplier_code", "name", "current_balance", "opening_balance")
                    if k in s_obj
                },
                "transactions": [
                    {
                        k: tx.get(k)
                        for k in ("date", "voucher_no", "type", "debit", "credit", "running_balance")
                        if k in tx
                    }
                    for tx in (data.get("transactions") or [])[:4]
                    if isinstance(tx, dict)
                ],
            }
        elif tool_name == "list_expense_categories" and isinstance(data.get("items"), list):
            cats = [
                str(it.get("name") or "").strip()
                for it in data["items"]
                if isinstance(it, dict) and str(it.get("name") or "").strip()
            ]
            compact = {"total": len(cats), "categories": cats}
        elif tool_name == "add_cash_sale_remainder":
            sale_obj = data.get("sale") if isinstance(data.get("sale"), dict) else {}
            compact = {
                k: data.get(k)
                for k in (
                    "dry_run", "committed", "date", "customer_name",
                    "target_day_totals", "already_entered_today",
                    "new_items_to_add", "new_items_added", "new_sale_grand_total",
                )
                if k in data
            }
            if sale_obj:
                compact["sale"] = sale_obj
        elif tool_name == "get_customer_snapshot":
            c_obj = data.get("customer") if isinstance(data.get("customer"), dict) else {}
            compact = {
                "date": data.get("date"),
                "customer": {
                    k: c_obj.get(k)
                    for k in ("id", "customer_code", "name", "physical_page_number", "current_balance")
                    if k in c_obj
                },
                "date_sales": (data.get("date_sales") or [])[:5],
                "date_collections": (data.get("date_collections") or [])[:5],
                "recent_sales": (data.get("recent_sales") or [])[:3],
            }
        elif tool_name == "get_collection_cash_out_status":
            compact = {
                "date": data.get("date"),
                "summary": data.get("summary"),
                "not_cashed_out": [
                    {k: r.get(k) for k in ("customer_name", "collected_amount", "cashed_out_amount", "pending_amount")}
                    for r in (data.get("not_cashed_out") or [])[:8]
                ],
                "partially_cashed_out": [
                    {k: r.get(k) for k in ("customer_name", "collected_amount", "cashed_out_amount", "pending_amount")}
                    for r in (data.get("partially_cashed_out") or [])[:8]
                ],
                "cashed_out": [
                    {k: r.get(k) for k in ("customer_name", "collected_amount", "cashed_out_amount", "pending_amount")}
                    for r in (data.get("cashed_out") or [])[:8]
                ],
            }
        elif tool_name == "reconcile_customer_daily_sales":
            sale_obj = data.get("sale") if isinstance(data.get("sale"), dict) else {}
            compact = {
                "customer_name": data.get("customer_name"),
                "invoice_no": sale_obj.get("invoice_no"),
                "grand_total": sale_obj.get("grand_total"),
                "paid_amount": sale_obj.get("paid_amount"),
                "due_amount": sale_obj.get("due_amount"),
                "payment_status": sale_obj.get("payment_status"),
                "delta_items": data.get("delta_items"),
                "combined_total_quantity": data.get("combined_total_quantity"),
                "combined_total_amount": data.get("combined_total_amount"),
                "needs_clarify": data.get("needs_clarify", False),
                "already_reconciled": data.get("already_reconciled", False),
            }
        elif "items" in data and isinstance(data["items"], list):
            all_items = [it for it in data["items"] if isinstance(it, dict)]
            max_items = 15 if tool_name in ("search_customers", "search_products", "search_suppliers") else 12
            trimmed_items = []
            for it in all_items[:max_items]:
                row = {
                    k: it[k]
                    for k in (
                        "id", "customer_code", "supplier_code", "product_code",
                        "invoice_no", "purchase_no", "collection_no", "return_no",
                        "voucher_no", "payment_no",
                        "name", "customer_name", "supplier_name", "product_name",
                        "category_name", "description", "items_count", "payment_status",
                        "payment_method", "physical_page_number", "phone",
                        "grand_total", "paid_amount", "due_amount", "amount",
                        "selling_price", "unit", "current_balance", "current_stock",
                        "sale_date", "expense_date", "collection_date", "payment_date",
                        "cash_out_date", "purchase_date", "return_date", "reason",
                    )
                    if k in it
                }
                if tool_name == "list_sales" and isinstance(it.get("items"), list):
                    row["items"] = [
                        {
                            "product": str((li.get("product") or {}).get("name") or li.get("product_name") or "").strip(),
                            "quantity": li.get("quantity"),
                            "total_price": li.get("total_price"),
                        }
                        for li in it["items"][:8]
                        if isinstance(li, dict)
                    ]
                trimmed_items.append(row)

            compact: Dict[str, Any] = {"total": data.get("total", len(all_items))}
            if isinstance(data.get("aggregate"), dict):
                compact["aggregate"] = data["aggregate"]
            if tool_name == "list_sales":
                compact["computed_summary"] = _summarize_sales_items(all_items)
            elif tool_name in (
                "list_collections", "list_expenses", "list_cash_outs",
                "list_supplier_payments", "list_purchases",
            ):
                dk = {
                    "list_collections": "collection_date",
                    "list_expenses": "expense_date",
                    "list_cash_outs": "cash_out_date",
                    "list_supplier_payments": "payment_date",
                    "list_purchases": "purchase_date",
                }[tool_name]
                sum_amt = 0.0
                dates_seen = set()
                for it in all_items:
                    if it.get(dk):
                        dates_seen.add(str(it[dk])[:10])
                    val_key = "grand_total" if tool_name == "list_purchases" else "amount"
                    sum_amt += _to_float_or_none(it.get(val_key)) or 0.0
                compact["computed_summary"] = {
                    "count": len(all_items),
                    "sum_amount": round(sum_amt, 2),
                    "dates": sorted(dates_seen)[:10],
                }
            compact["items"] = trimmed_items

    out_obj: Dict[str, Any] = {"ok": True, "data": compact}
    if mcp_res.get("already_exists"):
        out_obj["already_exists"] = True
    encoded = json.dumps(out_obj, ensure_ascii=False, default=str)
    max_chars = (
        2400
        if tool_name in (
            "list_expense_categories", "list_sales", "list_collections",
            "list_expenses", "list_cash_outs", "list_supplier_payments",
            "search_customers",
        )
        else 1200
    )
    if len(encoded) > max_chars:
        encoded = encoded[: max_chars - 3] + "...}"
    return encoded
