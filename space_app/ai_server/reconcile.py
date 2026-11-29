"""Daily customer egg sales delta reconciliation and Bengali sheet parsers."""

import difflib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    BN_TO_EN_DIGITS,
    PAGE_REF_RE,
    PRODUCT_SYNONYM_GROUPS,
    TEST_FIXTURE_NAME_RE,
)
from .formatter import _fmt_money, _fmt_qty, _to_float_or_none
from .mcp_client import (
    _get_business_today_date,
    call_mcp,
    get_live_catalog,
    invalidate_db_cache,
)
from .normalizer import (
    _direct_product_match,
    _norm_bn_orth,
    resolve_customer_alias,
    resolve_product_alias,
)

def _find_customer_record(
    ref: str, customers: List[Dict[str, Any]]
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Locate one exact/unique active customer record from catalog, or return ambiguous matches."""
    clean = str(ref or "").strip()
    active = [
        c for c in customers
        if isinstance(c, dict)
        and str(c.get("status") or "active").lower() == "active"
        and not TEST_FIXTURE_NAME_RE.search(str(c.get("name") or ""))
    ]
    if not clean or not active:
        return None, []

    ascii_clean = clean.translate(BN_TO_EN_DIGITS).strip()
    low = ascii_clean.lower()

    code_m = re.search(r"\b(cust-\d+)\b", low, re.I)
    if code_m:
        tc = code_m.group(1).lower()
        code_hits = [c for c in active if str(c.get("customer_code") or "").lower() == tc]
        if len(code_hits) == 1:
            return code_hits[0], []

    page_m = PAGE_REF_RE.match(ascii_clean)
    if page_m:
        pg = page_m.group(1)
        pg_hits = [c for c in active if str(c.get("physical_page_number") or "").strip() == pg]
        if len(pg_hits) == 1:
            return pg_hits[0], []
        if len(pg_hits) > 1:
            return None, pg_hits

    norm_ref = _norm_bn_orth(clean)
    exact_hits = [
        c for c in active
        if str(c.get("id") or "").lower() == low
        or str(c.get("customer_code") or "").lower() == low
        or _norm_bn_orth(c.get("name") or "") == norm_ref
    ]
    if len(exact_hits) == 1:
        return exact_hits[0], []
    if len(exact_hits) > 1:
        return None, exact_hits

    alias_notes: List[str] = []
    resolved = resolve_customer_alias(clean, active, alias_notes)
    if resolved != clean:
        r_norm = _norm_bn_orth(resolved)
        alias_hits = [
            c for c in active
            if _norm_bn_orth(c.get("name") or "") == r_norm
            or str(c.get("customer_code") or "").lower() == resolved.lower()
        ]
        if len(alias_hits) == 1:
            return alias_hits[0], []
        if len(alias_hits) > 1:
            return None, alias_hits

    sub_hits = [c for c in active if norm_ref and norm_ref in _norm_bn_orth(c.get("name") or "")]
    if len(sub_hits) == 1:
        return sub_hits[0], []
    if len(sub_hits) > 1:
        return None, sub_hits
    return None, []


def _extract_sale_line_items(sale_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract normalized product quantities and totals from a REST or mock SaleResponse."""
    out: List[Dict[str, Any]] = []
    for it in sale_obj.get("items") or []:
        if not isinstance(it, dict):
            continue
        prod_obj = it.get("product") if isinstance(it.get("product"), dict) else {}
        pname = str(prod_obj.get("name") or it.get("product_name") or "").strip()
        qty = _to_float_or_none(it.get("quantity")) or 0.0
        tp = _to_float_or_none(it.get("total_price"))
        if tp is None:
            up = _to_float_or_none(it.get("unit_price")) or 0.0
            disc = _to_float_or_none(it.get("discount")) or 0.0
            tp = max(0.0, qty * up - disc)
        out.append({"product": pname, "quantity": qty, "total_price": round(float(tp), 2)})
    return out


def _fetch_today_customer_sales(
    mcp_url: str,
    api_key: str,
    cust_obj: Dict[str, Any],
    target_date: str,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    """Fetch customer's sales for target_date WITH full item lines via Next Egg REST API (fallback MCP)."""
    cust_id = str(cust_obj.get("id") or "").strip()
    rest_base = re.sub(r"/mcp/?$", "", mcp_url.rstrip("/"))
    if rest_base and cust_id:
        q = urllib.parse.urlencode({
            "customer_id": cust_id,
            "start_date": target_date,
            "end_date": target_date,
            "page": 1,
            "size": 100,
        })
        sales_url = f"{rest_base}/sales?{q}"
        req = urllib.request.Request(
            sales_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": "NextEgg-AI-Agent/2.0",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            payload = body.get("data") if isinstance(body, dict) and isinstance(body.get("data"), dict) else body
            if isinstance(payload, dict) and isinstance(payload.get("items"), list):
                return payload["items"], None
        except Exception:
            pass

    mcp_args: Dict[str, Any] = {"start_date": target_date, "end_date": target_date, "size": 100}
    if cust_id:
        mcp_args["customer_id"] = cust_id
    else:
        mcp_args["customer"] = cust_obj.get("name") or cust_obj.get("customer_code") or ""
    ls = call_mcp("list_sales", mcp_args, mcp_url, api_key)
    if not ls.get("ok"):
        return None, str(ls.get("error") or "আজকের আগের বিক্রি তথ্য লোড করা যায়নি।")
    items = [s for s in ((ls.get("data") or {}).get("items") or []) if isinstance(s, dict)]
    if any(int(s.get("items_count") or 0) > 0 and not s.get("items") for s in items):
        return None, "আজকের আগের ইনভয়েসের পণ্যের বিস্তারিত লাইন পাওয়া যায়নি (REST API /sales সাড়া দেয়নি)।"
    return items, None


def _reconcile_clarify(msg: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a clean non-writing clarify outcome from reconcile_customer_daily_sales."""
    data = {"needs_clarify": True, "clarify_question": msg}
    if extra:
        data.update(extra)
    return {"ok": True, "is_error": False, "data": data, "error": None}


def _reconcile_error(msg: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a structured error response without modifying the ledger."""
    data = dict(extra or {})
    data["message"] = msg
    return {"ok": False, "is_error": True, "data": data, "error": msg}


def _execute_reconcile_customer_daily_sales(
    norm_args: Dict[str, Any],
    mcp_url: str,
    api_key: str,
    mapping_notes: List[str],
    source_text: str = "",
) -> Dict[str, Any]:
    """Deterministically reconcile a customer's whole-day egg totals against existing today invoices."""
    cust_ref = str(norm_args.get("customer") or "").strip()
    if not cust_ref:
        return _reconcile_clarify("কোন কাস্টমারের আজকের সারাদিনের বিক্রি অ্যাড করবো?")

    catalog = get_live_catalog(mcp_url, api_key)
    customers = catalog.get("customers", [])
    products = catalog.get("products", [])
    cust_obj, amb_custs = _find_customer_record(cust_ref, customers)
    if amb_custs:
        opts = ", ".join(
            f"{c.get('name', '—')} [{c.get('customer_code', '—')}]" for c in amb_custs[:6]
        )
        return _reconcile_clarify(f"'{cust_ref}' নামে একাধিক কাস্টমার পাওয়া গেছে ({opts}) — কোনটি নেব?")
    if not cust_obj:
        return _reconcile_clarify(f"'{cust_ref}' নামে কোনো কাস্টমার পাওয়া যায়নি — সঠিক নাম বা কোড বলবেন?")

    target_date = _get_business_today_date(mcp_url, api_key, norm_args.get("date"))
    subtract_existing = bool(norm_args.get("subtract_existing_today", True))

    existing_sales_raw: List[Dict[str, Any]] = []
    if subtract_existing:
        fetched_sales, fetch_err = _fetch_today_customer_sales(mcp_url, api_key, cust_obj, target_date)
        if fetch_err:
            return _reconcile_error(fetch_err)
        existing_sales_raw = fetched_sales or []

    existing_invoices: List[Dict[str, Any]] = []
    existing_total_qty = 0.0
    existing_total_amt = 0.0
    existing_by_prod: Dict[str, Dict[str, Any]] = {}

    for sale_obj in existing_sales_raw:
        line_items = _extract_sale_line_items(sale_obj)
        inv_qty = 0.0
        for li in line_items:
            p_resolved = resolve_product_alias(li["product"], products, mapping_notes)
            pkey = _norm_bn_orth(p_resolved)
            q = float(li["quantity"])
            tp = float(li["total_price"])
            inv_qty += q
            existing_total_qty += q
            slot = existing_by_prod.setdefault(pkey, {"name": p_resolved, "qty": 0.0, "amt": 0.0})
            slot["qty"] += q
            slot["amt"] = round(slot["amt"] + tp, 2)
        gt = _to_float_or_none(sale_obj.get("grand_total"))
        inv_amt = float(gt) if gt is not None else sum(li["total_price"] for li in line_items)
        existing_total_amt = round(existing_total_amt + inv_amt, 2)
        existing_invoices.append({
            "invoice_no": sale_obj.get("invoice_no") or "—",
            "grand_total": round(inv_amt, 2),
            "quantity_total": round(inv_qty, 4),
            "items": line_items,
        })

    # Aggregate specified items by resolved catalog product
    spec_merged: Dict[str, Dict[str, Any]] = {}
    spec_order: List[str] = []
    for raw_it in norm_args.get("specified_items") or []:
        if not isinstance(raw_it, dict):
            continue
        raw_p = str(raw_it.get("product") or "").strip()
        if not raw_p:
            return _reconcile_clarify("সব ডিমের প্রকার (যেমন সাদা ডিম / লাল ডিম / হাঁসের ডিম) স্পষ্ট করে লিখবেন?")
        res_p = resolve_product_alias(raw_p, products, mapping_notes)
        if products and not _direct_product_match(res_p, products):
            avail = ", ".join(str(p.get("name")) for p in products[:8] if p.get("name"))
            return _reconcile_clarify(f"'{raw_p}' নামে কোনো পণ্য খুঁজে পাওয়া যায়নি (পণ্য: {avail}) — কোন পণ্যটি হবে?")
        q = _to_float_or_none(raw_it.get("quantity"))
        if q is None or q <= 0:
            return _reconcile_clarify(f"{res_p}-এর কয় পিস বিক্রি হয়েছে?")
        tp = _to_float_or_none(raw_it.get("total_price"))
        if tp is None:
            up = _to_float_or_none(raw_it.get("unit_price"))
            if up is not None and up > 0:
                tp = round(q * up, 2)
        pk = _norm_bn_orth(res_p)
        if pk not in spec_merged:
            spec_merged[pk] = {"product": res_p, "quantity": q, "total_price": tp, "missing_price": tp is None or tp <= 0}
            spec_order.append(pk)
        else:
            spec_merged[pk]["quantity"] += q
            if tp is None or tp <= 0:
                spec_merged[pk]["missing_price"] = True
            elif spec_merged[pk]["total_price"] is not None:
                spec_merged[pk]["total_price"] = round(spec_merged[pk]["total_price"] + tp, 2)
            else:
                spec_merged[pk]["total_price"] = round(tp, 2)

    rem_prod_raw = str(norm_args.get("remainder_product") or "").strip()
    rem_prod = resolve_product_alias(rem_prod_raw, products, mapping_notes) if rem_prod_raw else ""
    if rem_prod and products and not _direct_product_match(rem_prod, products):
        avail = ", ".join(str(p.get("name")) for p in products[:8] if p.get("name"))
        return _reconcile_clarify(f"'{rem_prod_raw}' নামে কোনো পণ্য পাওয়া যায়নি (পণ্য: {avail}) — বাকি অংশটি কোন পণ্য হবে?")

    tot_qty = _to_float_or_none(norm_args.get("total_quantity"))
    if tot_qty is not None and tot_qty <= 0:
        tot_qty = None
    tot_amt = _to_float_or_none(norm_args.get("total_amount"))
    if tot_amt is not None and tot_amt <= 0:
        tot_amt = None

    if tot_qty is None and rem_prod:
        return _reconcile_clarify(f"সারাদিনের মোট কয় পিস ডিম বিক্রি হয়েছে তা জানালে বাকি {rem_prod} হিসাব করতে পারব।")
    if not spec_order and tot_qty is None:
        return _reconcile_clarify("বিক্রির ডিমের ধরন, সংখ্যা এবং মোট দাম লিখবেন?")

    # Compute delta quantities for specified items by subtracting matching existing today lines
    delta_specs: List[Dict[str, Any]] = []
    for pk in spec_order:
        it = spec_merged[pk]
        if rem_prod and _norm_bn_orth(rem_prod) == pk and tot_qty is not None:
            # If user both specified remainder_product and listed it in specified_items, treat remainder separately
            rem_prod = ""
        ex = existing_by_prod.get(pk, {"qty": 0.0, "amt": 0.0})
        d_qty = round(it["quantity"] - ex["qty"], 4)
        if d_qty < -1e-6:
            return _reconcile_clarify(
                f"{cust_obj.get('name')} এর নামে আজ ইতিমধ্যেই {_fmt_qty(ex['qty'])} পিস {it['product']} এন্ট্রি আছে, "
                f"যা আপনার বলা {_fmt_qty(it['quantity'])} পিসের চেয়ে বেশি — সংখ্যাটা যাচাই করে বলবেন?"
            )
        d_amt: Optional[float] = None
        if not it["missing_price"] and it["total_price"] is not None:
            d_amt = round(float(it["total_price"]) - ex["amt"], 2)
            if d_amt < -0.5 and d_qty >= 0:
                return _reconcile_clarify(
                    f"{cust_obj.get('name')}-এর আজকের আগের {it['product']} এন্ট্রি ({_fmt_money(ex['amt'])}) "
                    f"বলা দাম ({_fmt_money(it['total_price'])})-এর চেয়ে বেশি — দামটি যাচাই করবেন?"
                )
        delta_specs.append({
            "product": it["product"],
            "quantity": max(0.0, d_qty),
            "total_price": max(0.0, d_amt) if d_amt is not None else None,
            "is_remainder": False,
        })

    if tot_qty is not None:
        if tot_qty < existing_total_qty - 1e-6:
            return _reconcile_clarify(
                f"{cust_obj.get('name')}-এর নামে আজ ইতিমধ্যেই {_fmt_qty(existing_total_qty)} পিস ({_fmt_money(existing_total_amt)}) "
                f"বিক্রি এন্ট্রি আছে, যা মোট {_fmt_qty(tot_qty)} পিসের চেয়ে বেশি — মোট সংখ্যাটি যাচাই করবেন?"
            )
        total_delta_qty_needed = round(tot_qty - existing_total_qty, 4)
        spec_delta_qty_sum = round(sum(d["quantity"] for d in delta_specs), 4)
        rem_qty = round(total_delta_qty_needed - spec_delta_qty_sum, 4)
    else:
        total_delta_qty_needed = round(sum(d["quantity"] for d in delta_specs), 4)
        rem_qty = 0.0

    if rem_qty < -1e-6:
        over_qty = round(-rem_qty, 4)
        return _reconcile_clarify(
            f"আগের ইনভয়েস ({_fmt_qty(existing_total_qty)} পিস) ও উল্লেখিত ডিম যোগ করলে সারাদিনের মোট "
            f"{_fmt_qty(tot_qty)} পিসের চেয়ে {_fmt_qty(over_qty)} পিস বেশি হয়ে যাচ্ছে — সংখ্যাগুলো একটু যাচাই করে বলবেন?"
        )

    if rem_qty > 1e-6 and not rem_prod:
        return _reconcile_clarify(
            f"আজকের আগের হিসাব বাদ দিলে আরও {_fmt_qty(rem_qty)} পিস ডিম বাকি থাকছে — "
            f"এই {_fmt_qty(rem_qty)} পিস কোন প্রকারের ডিম (লাল ডিম / সাদা ডিম / হাঁসের ডিম)?"
        )

    # Check if already 100% reconciled
    nonzero_spec = [d for d in delta_specs if d["quantity"] > 1e-6]
    if not nonzero_spec and rem_qty <= 1e-6:
        return {
            "ok": True,
            "is_error": False,
            "data": {
                "already_reconciled": True,
                "customer_name": cust_obj.get("name"),
                "customer_code": cust_obj.get("customer_code"),
                "target_date": target_date,
                "existing_invoices": existing_invoices,
                "existing_total_quantity": round(existing_total_qty, 4),
                "existing_total_amount": round(existing_total_amt, 2),
            },
            "error": None,
        }

    # Resolve pricing for remainder or any single unknown-price item using total_amount
    total_delta_amt_needed: Optional[float] = None
    if tot_amt is not None:
        if tot_amt < existing_total_amt - 0.5:
            return _reconcile_clarify(
                f"{cust_obj.get('name')}-এর আজকের আগের বিক্রির মোট ({_fmt_money(existing_total_amt)}) "
                f"আপনার বলা সারাদিনের মোট ({_fmt_money(tot_amt)})-এর চেয়ে বেশি — মোট টাকা যাচাই করবেন?"
            )
        total_delta_amt_needed = round(tot_amt - existing_total_amt, 2)

    missing_specs = [d for d in nonzero_spec if d["total_price"] is None]
    delta_items_final: List[Dict[str, Any]] = list(nonzero_spec)
    if rem_qty > 1e-6:
        rem_item = {
            "product": rem_prod,
            "quantity": rem_qty,
            "total_price": None,
            "is_remainder": True,
        }
        delta_items_final.append(rem_item)
        missing_specs.append(rem_item)

    if len(missing_specs) == 1 and total_delta_amt_needed is not None:
        known_sum = sum(float(d["total_price"]) for d in delta_items_final if d["total_price"] is not None)
        solved = round(total_delta_amt_needed - known_sum, 2)
        if solved <= 0:
            miss = missing_specs[0]
            return _reconcile_clarify(
                f"আগের ইনভয়েস ও বাকি পণ্যের দাম বাদ দিলে {_fmt_qty(miss['quantity'])} পিস {miss['product']}-এর দাম "
                f"{_fmt_money(solved)} টাকা আসছে (০ বা কম) — মোট টাকা বা পণ্যের দামগুলো যাচাই করবেন?"
            )
        missing_specs[0]["total_price"] = solved
        missing_specs = []

    if missing_specs:
        first_miss = missing_specs[0]
        if first_miss.get("is_remainder"):
            ex_note = f"আজকের আগের {_fmt_qty(existing_total_qty)} পিস ({_fmt_money(existing_total_amt)}) বাদ দিলে " if existing_total_qty > 0 else ""
            return _reconcile_clarify(
                f"{ex_note}বাকি {_fmt_qty(first_miss['quantity'])} পিস {first_miss['product']} আসছে — "
                f"এই {_fmt_qty(first_miss['quantity'])} পিস {first_miss['product']}-এর মোট দাম কত টাকা (অথবা সারাদিনের মোট বিক্রির টাকা কত ছিল)?"
            )
        return _reconcile_clarify(
            f"{_fmt_qty(first_miss['quantity'])} পিস {first_miss['product']}-এর মোট দাম বা প্রতি পিস দর কত টাকা?"
        )

    # Build exact total_price create_sale items
    create_items = []
    delta_qty_total = 0.0
    delta_amt_total = 0.0
    for d in delta_items_final:
        q_clean = int(d["quantity"]) if float(d["quantity"]).is_integer() else round(float(d["quantity"]), 4)
        tp_clean = round(float(d["total_price"]), 2)
        delta_qty_total += float(q_clean)
        delta_amt_total = round(delta_amt_total + tp_clean, 2)
        create_items.append({
            "product": d["product"],
            "quantity": q_clean,
            "pricing_mode": "total_price",
            "unit_price": 0.0,
            "total_price": tp_clean,
        })

    paid_raw = norm_args.get("paid")
    paid_amt_raw = _to_float_or_none(norm_args.get("paid_amount"))
    src_no_rem = re.sub(
        r"বাকি\s*(?:গুলা|গুলো|গুলো|সব|অংশ)|বাকিগুলা|বাকিগুলো",
        " ",
        str(source_text or "").translate(BN_TO_EN_DIGITS),
    )
    explicit_due_in_src = bool(
        re.search(r"(?:বাকিতে|(?:^|[\s,।(\-])বাকি(?=$|[\s,।)\-])|\bdue\b|\bbaki\b)", src_no_rem, re.I)
    )
    if paid_amt_raw is not None:
        paid_amount = min(delta_amt_total, max(0.0, round(paid_amt_raw, 2)))
    elif isinstance(paid_raw, (int, float)) and not isinstance(paid_raw, bool):
        paid_amount = min(delta_amt_total, max(0.0, round(float(paid_raw), 2)))
    elif str(cust_obj.get("name") or "").strip() in ("নগদ বিক্রি", "নগদ বিক্রয়") and not explicit_due_in_src:
        paid_amount = delta_amt_total
    elif isinstance(paid_raw, bool):
        paid_amount = delta_amt_total if paid_raw else 0.0
    else:
        paid_amount = 0.0

    sale_args = {
        "customer": cust_obj.get("name") or cust_obj.get("customer_code"),
        "items": create_items,
        "paid_amount": round(paid_amount, 2),
    }
    sale_res = call_mcp("create_sale", sale_args, mcp_url, api_key)
    if not sale_res.get("ok"):
        return sale_res
    invalidate_db_cache(mcp_url, api_key)

    sale_payload = sale_res.get("data") if isinstance(sale_res.get("data"), dict) else {}
    sale_obj = sale_payload.get("sale") if isinstance(sale_payload.get("sale"), dict) else sale_payload
    return {
        "ok": True,
        "is_error": False,
        "data": {
            "customer_name": cust_obj.get("name"),
            "customer_code": cust_obj.get("customer_code"),
            "target_date": target_date,
            "existing_invoices": existing_invoices,
            "existing_total_quantity": round(existing_total_qty, 4),
            "existing_total_amount": round(existing_total_amt, 2),
            "delta_items": [
                {
                    "product": d["product"],
                    "quantity": int(d["quantity"]) if float(d["quantity"]).is_integer() else round(float(d["quantity"]), 4),
                    "total_price": round(float(d["total_price"]), 2),
                    "is_remainder": bool(d.get("is_remainder")),
                }
                for d in delta_items_final
            ],
            "delta_total_quantity": int(delta_qty_total) if float(delta_qty_total).is_integer() else round(delta_qty_total, 4),
            "delta_total_amount": round(delta_amt_total, 2),
            "combined_total_quantity": int(existing_total_qty + delta_qty_total)
            if float(existing_total_qty + delta_qty_total).is_integer()
            else round(existing_total_qty + delta_qty_total, 4),
            "combined_total_amount": round(existing_total_amt + delta_amt_total, 2),
            "sale": sale_obj,
        },
        "error": None,
    }


_STOPWORD_LATIN_TOKENS = {
    "ajke", "aj", "today", "aaj", "taka", "tk", "dise", "diyeche", "diya", "dilam",
    "dao", "daw", "de", "koro", "kore", "dore", "rate", "total", "mot", "baki",
    "nagad", "cash", "bank", "bkash", "nagad", "egg", "eggs", "dim", "deem",
    "sada", "white", "lal", "red", "brown", "hash", "haser", "duck", "deshi",
    "pcs", "pic", "piece", "sale", "bikri", "purchase", "kinlam", "collection",
    "joma", "aday", "koto", "ache", "ase", "nai", "nei", "ki", "kono", "ekhon",
    "akhon", "bhai", "vai", "er", "ar", "theke", "kase", "nise", "niyeche",
    "hello", "hi", "thik", "ase", "ok", "yes", "ha", "na", "please", "plz",
}


def _build_product_alias_patterns(products: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Return sorted (alias_pattern_lower, canonical_name) pairs longest-first."""
    alias_to_canon: Dict[str, str] = {}
    for pname, variants in PRODUCT_SYNONYM_GROUPS:
        canon = resolve_product_alias(pname, products, [])
        for al in [pname, *variants]:
            alias_to_canon[al.lower()] = canon
    for p in products:
        nm = str(p.get("name") or "").strip()
        if nm:
            alias_to_canon[nm.lower()] = nm
    # Ensure colloquial duck aliases map cleanly
    duck_canon = resolve_product_alias("হাঁসের ডিম", products, [])
    for al in ("হাঁসের ডিম", "হাসের ডিম", "হাঁস", "হাস"):
        alias_to_canon.setdefault(al, duck_canon)
    return sorted(alias_to_canon.items(), key=lambda kv: len(kv[0]), reverse=True)


def _extract_egg_mentions(clause: str, prod_patterns: List[Tuple[str, str]]) -> List[str]:
    """Find non-overlapping egg product mentions in a text segment in order of appearance."""
    low = str(clause or "").lower()
    hits: List[Tuple[int, int, str]] = []
    occupied = [False] * len(low)
    for alias, canon in prod_patterns:
        if len(alias) <= 3:
            pat = re.compile(rf"(?:^|[\s,।(\-]){re.escape(alias)}(?=$|[\s,।)\-])")
        else:
            pat = re.compile(re.escape(alias))
        for m in pat.finditer(low):
            s = m.start() + (1 if len(alias) <= 3 and m.group(0)[0] in " ,।(-" else 0)
            e = s + len(alias)
            if any(occupied[s:e]):
                continue
            for idx in range(s, e):
                occupied[idx] = True
            hits.append((s, e, canon))
    hits.sort(key=lambda x: x[0])
    out: List[str] = []
    for _s, _e, canon in hits:
        if canon not in out:
            out.append(canon)
    return out


def _match_header_customer(header_text: str, customers: List[Dict[str, Any]]) -> Optional[str]:
    """Identify an existing active customer in the header portion of a daily reconcile request."""
    clean = str(header_text or "").strip()
    if not clean or not customers:
        return None
    ascii_clean = clean.translate(BN_TO_EN_DIGITS)
    active = [
        c for c in customers
        if isinstance(c, dict)
        and str(c.get("status") or "active").lower() == "active"
        and not TEST_FIXTURE_NAME_RE.search(str(c.get("name") or ""))
    ]
    code_m = re.search(r"\b(cust-\d+)\b", ascii_clean, re.I)
    if code_m:
        tc = code_m.group(1).lower()
        for c in active:
            if str(c.get("customer_code") or "").lower() == tc:
                return str(c.get("name") or code_m.group(1).upper()).strip()

    # Exact substring match of any active customer's name (longest first so "নগদ বিক্রি" hits cleanly)
    low = ascii_clean.lower()
    by_len = sorted(active, key=lambda c: len(str(c.get("name") or "")), reverse=True)
    for c in by_len:
        cname = str(c.get("name") or "").strip()
        if len(cname) >= 2 and cname.lower() in low:
            return cname

    if re.search(r"(নগদ\s*(?:বিক্রি|কাস্টমার)|nogod\s*bikri)", low):
        return resolve_customer_alias("নগদ বিক্রি", active, [])

    # Try Banglish 2-gram / 1-gram tokens against customer aliases
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-']*", ascii_clean)
    for n in (2, 1):
        for i in range(0, len(words) - n + 1):
            span = " ".join(words[i:i + n])
            if all(w.lower() in _STOPWORD_LATIN_TOKENS for w in words[i:i + n]):
                continue
            notes: List[str] = []
            res = resolve_customer_alias(span, active, notes)
            if res != span and notes:
                return res
    return None


def _clean_numeric_noise(text_ascii: str) -> str:
    """Mask customer codes, page numbers, and phones before reading quantities/money."""
    s = re.sub(r"\bcust-\d+\b", " ", text_ascii, flags=re.I)
    s = re.sub(r"\b(?:page|পাতা)\s*#?\s*\d+\b", " ", s, flags=re.I)
    s = re.sub(r"\b01[3-9]\d{8}\b", " ", s)
    return s


def _parse_clause_qty_and_amount(clause_ascii: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract (quantity, total_price) from one Bengali/Banglish breakdown clause cleanly."""
    cleaned = _clean_numeric_noise(clause_ascii)
    matches = list(re.finditer(r"(\d+(?:\.\d+)?)\s*([^\s,।;()]*)", cleaned))
    if len(matches) < 2:
        return None, None
    nums = [(float(m.group(1)), m.group(2).lower(), cleaned[max(0, m.start() - 12):m.end() + 14].lower()) for m in matches]
    for a_idx in range(len(nums) - 1):
        v1, u1, ctx1 = nums[a_idx]
        v2, u2, ctx2 = nums[a_idx + 1]
        if v1 <= 0 or v2 <= 0:
            continue
        # Rate pattern: "<qty> ... <rate> করে/দরে/@"
        if any(k in ctx2 for k in ("করে", "দরে", "kore", "dore", "@", "প্রতি")) and 2.5 <= v2 <= 45.0:
            return v1, round(v1 * v2, 2)
        # Standard qty then total_price
        ratio12 = v2 / v1 if v1 > 0 else 0.0
        u1_c = re.sub(r"[।,;:.\-\"']+$", "", u1)
        u2_c = re.sub(r"[।,;:.\-\"']+$", "", u2)
        has_money1 = u1_c in ("টাকা", "টাকায়", "টাকায়", "টাকার", "tk", "taka")
        has_qty2 = u2_c in ("টা", "টি", "পিস", "pcs", "pc")
        if not has_money1 and not has_qty2 and 2.5 <= ratio12 <= 50.0:
            tp = int(v2) if v2.is_integer() else round(v2, 2)
            q = int(v1) if v1.is_integer() else round(v1, 4)
            return q, float(tp)
        # Reversed money then qty when explicitly tagged ("682 টাকায় 87 পিস")
        ratio21 = v1 / v2 if v2 > 0 else 0.0
        if has_money1 and has_qty2 and 2.5 <= ratio21 <= 50.0:
            tp = int(v1) if v1.is_integer() else round(v1, 2)
            q = int(v2) if v2.is_integer() else round(v2, 4)
            return q, float(tp)
    return None, None


def _try_parse_daily_reconcile_request(
    user_text: str,
    mcp_url: Optional[str],
    api_key: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Deterministically extract reconcile_customer_daily_sales args for messy whole-day egg prompts."""
    clean = str(user_text or "").strip()
    if not clean or len(clean) < 25 or not mcp_url or not api_key:
        return None
    if re.search(r"(?:^|\n)\s*[1-9][\).\:]", clean):
        return None

    ascii_txt = clean.translate(BN_TO_EN_DIGITS)
    total_cue = bool(re.search(r"(টোটাল|মোট|সর্বমোট|সারাদিন|সারাদিনে|\btotal\b)", ascii_txt, re.I))
    prior_cue = bool(re.search(
        r"(আগের.{0,30}(?:ইনভ[য়েএ]স|ইনভেন্স|বিল|চালান|মেমো|হিসাব|এন্ট্রি)"
        r"|(?:ইনভ[য়েএ]স|ইনভেন্স).{0,25}(?:অ্যাড|এ্যাড|এড|আছে|বাদ|বিয়োগ|নিয়েই|নিয়েই)"
        r"|আগেরগুলা|ওইগুলো\s*নিয়েই|ওইগুলো\s*নিয়েই|ওইগুলা\s*নিয়েই|বাদ\s*দিয়ে|বিয়োগ\s*করে)",
        ascii_txt,
        re.I,
    ))
    rem_cue = bool(re.search(r"(বাকি\s*(?:গুলা|গুলো|গুলো|সব|অংশ)|বাকিগুলা|বাকিগুলো)", ascii_txt, re.I))
    if not (total_cue and (prior_cue or rem_cue)):
        return None

    try:
        catalog = get_live_catalog(mcp_url, api_key)
    except Exception:
        return None
    customers = catalog.get("customers", [])
    products = catalog.get("products", [])
    prod_patterns = _build_product_alias_patterns(products)

    # Extract parenthetical product hints e.g. (সাদা ডিম, লাল ডিম আর হাসের ডিম)
    paren_hints: List[str] = []
    def _collect_paren(m):
        for p in _extract_egg_mentions(m.group(0), prod_patterns):
            if p not in paren_hints:
                paren_hints.append(p)
        return " "
    no_paren_ascii = re.sub(r"\([^)]{3,120}\)", _collect_paren, ascii_txt)
    all_prods_body = _extract_egg_mentions(no_paren_ascii, prod_patterns)
    if not prior_cue and len(all_prods_body) < 2 and len(paren_hints) < 2:
        return None

    # Split into header + breakdown
    split_m = re.search(
        r"(এর\s*মধ্যে|ভিন্ন\s*প্রকার(?:\s*এর)?|আজকে\s*বিক্রি\s*হয়েছে|আজকে\s*বিক্রি\s*হয়েছে)",
        no_paren_ascii,
        re.I,
    )
    if split_m:
        header_part = no_paren_ascii[:split_m.start()]
        body_part = no_paren_ascii[split_m.end():]
    else:
        sent_m = re.search(r"[।;:]\s*", no_paren_ascii)
        if not sent_m:
            return None
        header_part = no_paren_ascii[:sent_m.start()]
        body_part = no_paren_ascii[sent_m.end():]

    cust_name = _match_header_customer(header_part, customers) or _match_header_customer(ascii_txt, customers)
    if not cust_name:
        return None

    # Header total_quantity and optional total_amount
    hdr_clean = _clean_numeric_noise(header_part)
    hdr_nums = list(re.finditer(r"(\d+(?:\.\d+)?)\s*([^\s,।;()]*)", hdr_clean))
    tot_qty: Optional[float] = None
    tot_amt: Optional[float] = None
    for idx_m, m in enumerate(hdr_nums):
        val = float(m.group(1))
        unit = m.group(2).lower()
        prev_ctx = hdr_clean[max(0, m.start() - 18):m.start()].lower()
        if any(k in unit for k in ("টাকা", "tk", "taka")):
            if tot_amt is None:
                tot_amt = val
        elif any(k in unit for k in ("টা", "টি", "পিস", "pcs", "pc")) or any(k in prev_ctx for k in ("ডিম", "মোট", "টোটাল", "সর্বমোট", "total")):
            if tot_qty is None:
                tot_qty = val
        elif tot_qty is not None and tot_amt is None and val > tot_qty * 2.0:
            tot_amt = val
    if tot_qty is None or tot_qty <= 0:
        return None

    # Split breakdown clauses cleanly on conjunctions/punctuation
    raw_clauses = [c.strip() for c in re.split(r"(?:[,;।।\n]+|\s+(?:আর|এবং|তারপর)\s+)", body_part) if c.strip()]
    spec_items: List[Dict[str, Any]] = []
    rem_product: Optional[str] = None
    unlabeled_specs: List[Dict[str, Any]] = []
    seen_prods = set()

    for cl in raw_clauses:
        if re.search(r"(ইনভ[য়েএ]স|ইনভেন্স|ওইগুলো|ওইগুলা|সেই\s*অনুসারে|বিয়োগ\s*করে|বাদ\s*দিয়ে|অ্যাড\s*করে)", cl) and not _extract_egg_mentions(cl, prod_patterns):
            continue
        prods = _extract_egg_mentions(cl, prod_patterns)
        has_rem_word = bool(re.search(r"(বাকি\s*(?:গুলা|গুলো|গুলো|সব|অংশ)?|বাকিগুলা|বাকিগুলো)", cl))
        q, tp = _parse_clause_qty_and_amount(cl)

        if len(prods) == 1:
            p = prods[0]
            if q is not None and tp is not None:
                spec_items.append({"product": p, "quantity": q, "total_price": tp})
                seen_prods.add(p)
            elif has_rem_word and rem_product is None:
                rem_product = p
                seen_prods.add(p)
        elif len(prods) == 0 and q is not None and tp is not None:
            unlabeled_specs.append({"quantity": q, "total_price": tp})

    if unlabeled_specs and paren_hints:
        remaining_hints = [p for p in paren_hints if p not in seen_prods]
        if len(unlabeled_specs) == 1 and len(remaining_hints) >= 1:
            spec_items.insert(0, {
                "product": remaining_hints[0],
                "quantity": unlabeled_specs[0]["quantity"],
                "total_price": unlabeled_specs[0]["total_price"],
            })
            seen_prods.add(remaining_hints[0])
            unlabeled_specs.clear()

    if unlabeled_specs or not spec_items:
        return None
    spec_qty_sum = sum(float(it["quantity"]) for it in spec_items)
    spec_amt_sum = sum(float(it["total_price"]) for it in spec_items)
    if spec_qty_sum >= tot_qty:
        return None
    if tot_amt is not None and spec_amt_sum >= tot_amt:
        return None

    # Detect explicit cash vs due (excluding "বাকি গুলা"/"বাকিগুলো")
    txt_no_rem = re.sub(r"বাকি\s*(?:গুলা|গুলো|গুলো|সব|অংশ)|বাকিগুলা|বাকিগুলো", " ", ascii_txt)
    if re.search(r"(?:বাকিতে|(?:^|[\s,।(\-])বাকি(?=$|[\s,।)\-])|\bdue\b|\bbaki\b)", txt_no_rem, re.I):
        paid_val: Optional[bool] = False
    elif re.search(r"(?:নগদ|ক্যাশ|পেইড|\bpaid\b|\bcash\b)", txt_no_rem, re.I) or cust_name == "নগদ বিক্রি":
        paid_val = True
    else:
        paid_val = None

    return {
        "customer": cust_name,
        "total_quantity": int(tot_qty) if float(tot_qty).is_integer() else tot_qty,
        "total_amount": (int(tot_amt) if float(tot_amt).is_integer() else round(float(tot_amt), 2)) if tot_amt is not None else None,
        "paid": paid_val,
        "specified_items": spec_items,
        "remainder_product": rem_product,
        "subtract_existing_today": True,
    }
