"""Safety guards, live-entity prompt annotations, and spoken Bengali number parsing."""

import copy
import datetime
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from .config import BN_TO_EN_DIGITS, TEST_FIXTURE_NAME_RE
from .formatter import _to_float_or_none
from .mcp_client import _get_business_today_date, call_mcp, get_live_catalog
from .normalizer import (
    _norm_bn_orth,
    _strip_bn_inflection,
    reconcile_collection_cash_out_status,
    resolve_customer_alias,
)
from .reconcile import _STOPWORD_LATIN_TOKENS

_QUOTED_REASON_RE = re.compile(r'["“][^"”]*["”]')
_CASH_OUT_MARKER_RE = re.compile(r"(?:ক্যাশ\s*আউট|ক্যাশআউট|cash[\s_-]*out)", re.I)
_REASON_MARKER_RE = re.compile(
    r"(?:রিজন|কারণ|reason|memo|note)\s*(?:দাও|হবে|হলো|হল|লিখো|লিখ|করো|হিসেবে|is|:|=)?",
    re.I,
)


def strip_cash_out_reason_text(text: str) -> str:
    """Strip quoted strings (and trailing reason body after cash-out cue) before customer matching."""
    cleaned = _QUOTED_REASON_RE.sub(" ", str(text or ""))
    if _CASH_OUT_MARKER_RE.search(cleaned):
        cleaned = re.sub(
            r"(?:রিজন|কারণ|reason)\s*(?:দাও|হবে|হলো|হল|লিখো|লিখ|করো|হিসেবে|is|:|=).*$",
            " ",
            cleaned,
            flags=re.I | re.DOTALL,
        )
    return cleaned.strip()


def is_explicit_single_cash_out_with_reason(text: str) -> bool:
    """Return True when the prompt explicitly requests a single cash_out with a reason/note."""
    raw = str(text or "")
    outside = strip_cash_out_reason_text(raw)
    if not outside or not _CASH_OUT_MARKER_RE.search(outside):
        return False
    has_reason = bool(_REASON_MARKER_RE.search(outside) or _QUOTED_REASON_RE.search(raw))
    if not has_reason:
        return False
    has_other_cmd = bool(
        re.search(
            r"(?:প্রতিটা|প্রতিটি|সবগুলো|সবগুলা|আলাদা\s*আলাদা|কালেকশন\s*(?:অ্যাড|এড|এন্ট্রি|কর|দাও)|বিক্রি\s*(?:অ্যাড|এড|কর|দাও)|খরচ\s*(?:অ্যাড|এড|কর|দাও))",
            outside,
            re.I,
        )
    )
    return not has_other_cmd


def _annotate_live_entities_for_model(
    trimmed: List[Dict[str, str]],
    mcp_url: Optional[str],
    api_key: Optional[str],
) -> List[Dict[str, str]]:
    """Inject safe non-numeric live hints (dates, matched customer names/codes) into model prompt copy."""
    if not trimmed or not mcp_url or not api_key:
        return trimmed
    last_msg = trimmed[-1]
    if last_msg.get("role") != "user":
        return trimmed

    out = copy.deepcopy(trimmed)
    last_txt = str(last_msg.get("content") or "")
    last_nfc = unicodedata.normalize("NFC", last_txt)
    cash_out_single_mode = is_explicit_single_cash_out_with_reason(last_nfc)
    scan_nfc = strip_cash_out_reason_text(last_nfc) if cash_out_single_mode else last_nfc
    notes: List[str] = []
    try:
        catalog = get_live_catalog(mcp_url, api_key)
        customers = [
            c for c in catalog.get("customers", [])
            if isinstance(c, dict)
            and str(c.get("status") or "active").lower() == "active"
            and not TEST_FIXTURE_NAME_RE.search(str(c.get("name") or ""))
        ]
        suppliers = [
            s for s in catalog.get("suppliers", [])
            if isinstance(s, dict)
            and str(s.get("status") or "active").lower() == "active"
            and not TEST_FIXTURE_NAME_RE.search(str(s.get("name") or ""))
        ]
    except Exception:
        customers = []
        suppliers = []

    bn_stems = set()
    for tok in re.findall(r"[\u0980-\u09FF\-]+", scan_nfc):
        for st in _strip_bn_inflection(tok):
            bn_stems.add(st.lower())
    bn_stems_orth = {_norm_bn_orth(st) for st in bn_stems if len(st) >= 2}

    matched_custs: List[Dict[str, Any]] = []
    seen_cids = set()
    ascii_u = scan_nfc.translate(BN_TO_EN_DIGITS)
    last_orth = _norm_bn_orth(scan_nfc)
    # 1. Exact customer code, Bengali substring match, or Bengali inflection stem match
    for c in customers:
        cname = unicodedata.normalize("NFC", str(c.get("name") or "").strip())
        ccode = str(c.get("customer_code") or "").strip()
        cname_low = cname.lower()
        first_tok = cname_low.split()[0] if cname_low.split() else ""
        matched_bn = (
            (len(cname) >= 2 and cname in scan_nfc)
            or (len(cname) >= 2 and cname_low in bn_stems)
            or (len(first_tok) >= 2 and first_tok in bn_stems)
        )
        if (ccode and ccode.lower() in ascii_u.lower()) or matched_bn:
            cid = str(c.get("id") or cname)
            if cid not in seen_cids:
                seen_cids.add(cid)
                matched_custs.append(c)

    # 2. Match live suppliers (code, substring, first-token stem, or fuzzy Bengali typo)
    matched_supps: List[Dict[str, Any]] = []
    seen_sids = set()
    for s in suppliers:
        sname = unicodedata.normalize("NFC", str(s.get("name") or "").strip())
        scode = str(s.get("supplier_code") or "").strip()
        sname_low = sname.lower()
        sname_orth = _norm_bn_orth(sname)
        first_tok = sname_low.split()[0] if sname_low.split() else ""
        first_orth = _norm_bn_orth(first_tok) if first_tok else ""
        matched_s = (
            (scode and scode.lower() in ascii_u.lower())
            or (len(sname) >= 2 and sname in scan_nfc)
            or (len(sname_orth) >= 2 and sname_orth in last_orth)
            or (len(sname) >= 2 and sname_low in bn_stems)
            or (len(first_tok) >= 2 and first_tok in bn_stems)
            or (len(first_orth) >= 2 and first_orth in bn_stems_orth)
        )
        if matched_s:
            sid = str(s.get("id") or sname)
            if sid not in seen_sids:
                seen_sids.add(sid)
                matched_supps.append(s)

    # 2b. Banglish word matching -> e.g. "Baten ajke 5000 taka dise" matches "বাতেন"
    if not matched_custs and customers:
        words = re.findall(r"[A-Za-z][A-Za-z0-9\-']*", ascii_u)
        for n in (2, 1):
            for i in range(0, len(words) - n + 1):
                toks = words[i:i + n]
                if all(w.lower() in _STOPWORD_LATIN_TOKENS for w in toks):
                    continue
                span = " ".join(toks)
                tmp_notes: List[str] = []
                res = resolve_customer_alias(span, customers, tmp_notes)
                if res != span and tmp_notes:
                    for c in customers:
                        if unicodedata.normalize("NFC", str(c.get("name") or "").strip()) == res:
                            cid = str(c.get("id") or res)
                            if cid not in seen_cids:
                                seen_cids.add(cid)
                                matched_custs.append(c)
                                notes.append(f'"{span}"="{res}" [{c.get("customer_code", "")}]')

    # Suppress shadowed shorter customer prefixes (e.g. "ইমন" inside exact supplier "ইমন ডিমের আড়ৎ")
    # unless user explicitly asks about customer/supplier distinction or cites a CUST code.
    explicit_cust_cue = bool(
        re.search(r"(কাস্টমার|নাকি|\bCUST-\d+\b|কালেকশন|customer)", ascii_u, re.I)
    )
    if matched_supps and matched_custs and not explicit_cust_cue:
        exact_supp_orths = [
            _norm_bn_orth(str(s.get("name") or "").strip())
            for s in matched_supps
            if len(_norm_bn_orth(str(s.get("name") or "").strip())) >= 4
            and _norm_bn_orth(str(s.get("name") or "").strip()) in last_orth
        ]
        if exact_supp_orths:
            matched_custs = [
                c for c in matched_custs
                if not any(
                    _norm_bn_orth(str(c.get("name") or "").strip())
                    and len(_norm_bn_orth(str(c.get("name") or "").strip())) < len(so)
                    and _norm_bn_orth(str(c.get("name") or "").strip()) in so
                    for so in exact_supp_orths
                )
            ]

    # Deduplicate shorter customer names shadowed by an explicitly matched longer customer name in the same prompt
    # (e.g. "শহীদুল্লাহ" shadowed by "শহীদুল্লাহ গিটু") so multi-customer lists don't waste slots.
    if len(matched_custs) > 1:
        exact_cust_orths = [
            _norm_bn_orth(str(c.get("name") or "").strip())
            for c in matched_custs
            if len(_norm_bn_orth(str(c.get("name") or "").strip())) >= 5
            and _norm_bn_orth(str(c.get("name") or "").strip()) in last_orth
        ]
        if exact_cust_orths:
            matched_custs = [
                c for c in matched_custs
                if not any(
                    _norm_bn_orth(str(c.get("name") or "").strip())
                    and len(_norm_bn_orth(str(c.get("name") or "").strip())) < len(co)
                    and _norm_bn_orth(str(c.get("name") or "").strip()) in co
                    for co in exact_cust_orths
                )
            ]

    # Follow-up pronoun / item-lookup context: recover active supplier or customer from recent turns
    followup_supp_hint = ""
    followup_cust_hint = ""
    if (
        not matched_custs
        and not matched_supps
        and len(trimmed) >= 2
        and suppliers
        and re.search(r"(তার|তাকে|ওনার|উনার|সে\b|এর\s+বাকি|বর্তমান\s+বাকি|লেজার)", last_nfc)
    ):
        prev_blob = "\n".join(str(m.get("content") or "") for m in trimmed[-3:-1])
        prev_orth = _norm_bn_orth(prev_blob)
        for s in sorted(suppliers, key=lambda x: len(str(x.get("name") or "")), reverse=True):
            sn = unicodedata.normalize("NFC", str(s.get("name") or "").strip())
            so = _norm_bn_orth(sn)
            sc = str(s.get("supplier_code") or "").strip()
            if (len(so) >= 4 and so in prev_orth) or (sc and sc.lower() in prev_blob.lower()):
                matched_supps.append(s)
                followup_supp_hint = f'পূর্বের প্রসঙ্গ সাপ্লায়ার: "{sn}" [{sc}] (বাকি/লেজার দেখতে get_supplier_ledger ব্যবহার করুন)'
                break
    if (
        not matched_custs
        and not matched_supps
        and len(trimmed) >= 2
        and customers
        and re.search(r"(মালামাল|মাল|শেষ\s*বিল|ইনভয়েস|ইনভয়েস|কালেকশন\s*না|দেখো\s*পারো|ভালো\s*করে\s*দেখো|তার|ওনার)", last_nfc)
    ):
        prev_blob = "\n".join(str(m.get("content") or "") for m in trimmed[-4:-1])
        prev_orth = _norm_bn_orth(prev_blob)
        for c in sorted(customers, key=lambda x: len(str(x.get("name") or "")), reverse=True):
            cn = unicodedata.normalize("NFC", str(c.get("name") or "").strip())
            co = _norm_bn_orth(cn)
            cc = str(c.get("customer_code") or "").strip()
            if (len(co) >= 4 and co in prev_orth) or (cc and cc.lower() in prev_blob.lower()):
                matched_custs.append(c)
                if re.search(r"(মালামাল|মাল|শেষ\s*বিল|ইনভয়েস|ইনভয়েস|কালেকশন\s*না)", last_nfc):
                    followup_cust_hint = f'পূর্বের প্রসঙ্গ কাস্টমার: "{cn}" [{cc}] (সর্বশেষ মালামাল/আইটেম দেখতে list_sales(search="{cn}", size=5) ব্যবহার করুন)'
                break

    hints: List[str] = []
    asks_past_date = bool(
        re.search(
            r"(গতকাল|গত\s*কাল|গত\s*দিন|গতদিন|আগের\s*দিন|কালকের|কালকে|পরশু|yesterday|gotokal|gotokaler|kalker|kalke|previous\s+day)",
            last_txt,
            re.I,
        )
    )
    if asks_past_date or re.search(
        r"(আজ|আজকে|আজকের|today|ajke|তারিখ|সারাদিন|এইমাত্র|এখন|রিপোর্ট|ক্যাশ|report|cash|হিসাব|hisab|milaw|মিলাও)",
        last_txt,
        re.I,
    ):
        try:
            today = _get_business_today_date(mcp_url, api_key)
            if asks_past_date:
                yest = (datetime.date.fromisoformat(today) - datetime.timedelta(days=1)).isoformat()
                hints.append(f"আজকের তারিখ: {today} | গতকালের তারিখ: {yest} (YYYY-MM-DD ব্যবহার করুন)")
            else:
                hints.append(f"আজকের তারিখ: {today}")
        except Exception:
            pass
    if notes:
        hints.append("কাস্টমার মিল: " + ", ".join(notes[:6]))
    elif followup_cust_hint:
        hints.append(followup_cust_hint)
    elif matched_custs:
        hints.append(
            "কাস্টমার: "
            + ", ".join(
                f'"{c.get("name")}" [{c.get("customer_code", "")}]'
                for c in matched_custs[:12]
            )
        )
    if followup_supp_hint:
        hints.append(followup_supp_hint)
    elif matched_supps:
        hints.append(
            "সাপ্লায়ার: "
            + ", ".join(
                f'"{s.get("name")}" [{s.get("supplier_code", "")}]'
                for s in matched_supps[:4]
            )
        )
    if re.search(r"\bCUST-\d+\b", ascii_u, re.I):
        hints.append("কোড থাকলে 'customer' ফিল্ডে সেই CUST-xxxxx কোড ব্যবহার করুন")
    if re.search(r"\bSUP-\d+\b", ascii_u, re.I):
        hints.append("কোড থাকলে 'supplier' ফিল্ডে সেই SUP-xxxxx কোড ব্যবহার করুন")
    if len(trimmed) >= 2 and re.search(r"(বাকি|পাই|পাওনা|ব্যালেন্স|baki|pai|balance|due)", last_txt, re.I):
        hints.append("নিয়ম: বাকি বা পাওনা জানতে কখনোই আগের চ্যাট দেখে অনুমান করবেন না, সবসময় লাইভ get_customer_ledger বা get_supplier_ledger কল করুন।")
    if (
        len(trimmed) >= 2
        and re.search(r"(?:মোট|টোটাল|সর্বমোট|কত\s*পিস|কয়\s*পিস|কয়\s*পিস|কয়টি|কয়টি|কয়টা|কয়টা)", last_nfc)
        and re.search(r"(?:পিস|ডিম|বিক্রি|কালেকশন)", last_nfc)
        and not re.search(r"(?:অ্যাড|এড|এন্ট্রি|সেভ|করে\s*দাও|করো|দাও|দিন)(?=\s|$|[,.!?])", last_nfc)
    ):
        hints.append(
            "নিয়ম: মোট পিস বা বাকি/নগদ বিক্রির সংখ্যা মনে মনে যোগ করবেন না — "
            "সঠিক সংখ্যা নিশ্চিত করতে লাইভ list_sales / get_daily_summary কল করুন অথবা চ্যাটের '📦 মোট পরিমাণ' থেকে হুবহু লিখুন।"
        )
    if re.search(r"(সাপ্লা[ইয়য]|আড়[তৎড]|আড়[তৎড]|নাই\?|আছে\?|চেষ্টা|সার্চ|খুঁজ|নাকি|আশে\s*পাশে|supplier)", last_txt, re.I):
        hints.append("নিয়ম: কোনো কাস্টমার বা সাপ্লায়ার আছে কিনা জানতে আগের চ্যাট দেখে অনুমান করবেন না, সবসময় লাইভ search_customers / search_suppliers কল করুন।")

    if cash_out_single_mode:
        hints.append(
            "নিয়ম: এটি একটি একক ক্যাশ আউট অনুরোধ — রিজন/কোটেশনের ভেতরের নাম বা অঙ্ক আলাদা কালেকশন নয়; "
            "সরাসরি একবার create_cash_out(amount, reason) কল করুন (plan বা create_collection নয়)।"
        )
    elif (
        _CASH_OUT_MARKER_RE.search(last_nfc)
        and len(trimmed) >= 2
        and re.search(r"(?:হয়েছে|হয়েছে|হইছে|করসি|করেছি|নাকি|আছে\s*কি|হল\s*কি|হলো\s*কি)", last_nfc)
        and not re.search(r"(?:করে\s*দাও|করো|করুন|করেন|দাও|দিন)(?=\s|$|[,.!?])", last_nfc)
    ):
        hints.append(
            "নিয়ম: কোনো কাস্টমারের টাকা ক্যাশ আউট হয়েছে কি না জানতে আগের চ্যাট দেখে উত্তর দেবেন না — "
            "সবসময় লাইভ get_collection_cash_out_status(date=\"today\") কল করে যাচাই করুন।"
        )
    elif (
        _CASH_OUT_MARKER_RE.search(last_nfc)
        and not matched_custs
        and re.search(r"(?:সকল|সকলের|সব|সবগুলো|সবগুলা|যাদের|কালেকশন|আদায়|আদায়|জমা|বাকি\s*আছে)", last_nfc)
    ):
        try:
            tdate_hint = _get_business_today_date(mcp_url, api_key)
            co_status = call_mcp("get_collection_cash_out_status", {"date": tdate_hint}, mcp_url, api_key)
            if co_status.get("ok") and isinstance(co_status.get("data"), dict):
                st_data = reconcile_collection_cash_out_status(co_status["data"])
                pending_rows = [
                    r for r in ((st_data.get("not_cashed_out") or []) + (st_data.get("partially_cashed_out") or []))
                    if isinstance(r, dict) and str(r.get("customer_name") or "").strip()
                ]
                if pending_rows:
                    items_s = ", ".join(
                        f'"{str(r.get("customer_name")).strip()}" (৳{r.get("pending_amount") or r.get("collected_amount")})'
                        for r in pending_rows[:12]
                    )
                    if len(pending_rows) >= 2:
                        hints.append(
                            f"আজকে ({tdate_hint}) ক্যাশ আউট বাকি কালেকশন ({len(pending_rows)} জন): {items_s} "
                            f"(নিয়ম: প্রশ্ন/পুনরাবৃত্তি না করে সরাসরি plan দিয়ে এদের প্রত্যেকের জন্য "
                            f"create_cash_out(source_type=\"customer_collection\", customer=\"...\", date=\"{tdate_hint}\") চালান)"
                        )
                    else:
                        one_name = str(pending_rows[0].get("customer_name")).strip()
                        hints.append(
                            f"আজকে ({tdate_hint}) ক্যাশ আউট বাকি কালেকশন: {items_s} "
                            f"(সরাসরি create_cash_out(source_type=\"customer_collection\", customer=\"{one_name}\", date=\"{tdate_hint}\") কল করুন)"
                        )
                else:
                    hints.append(
                        f"আজকের ({tdate_hint}) সকল কালেকশন ইতোমধ্যে ক্যাশ আউট হয়ে গেছে (বাকি ৳0) — get_collection_cash_out_status কল করে নিশ্চিত করুন।"
                    )
        except Exception:
            pass

    if hints:
        out[-1]["content"] = f"[লাইভ তথ্য: {' | '.join(hints)}]\n{last_txt}"
    return out


_BN_NUM_WORDS = {
    "শূন্য": 0, "এক": 1, "দুই": 2, "দু": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "পাচ": 5,
    "ছয়": 6, "ছয়": 6, "সাত": 7, "আট": 8, "নয়": 9, "নয়": 9, "দশ": 10,
    "এগারো": 11, "এগার": 11, "বারো": 12, "বার": 12, "তেরো": 13, "তের": 13,
    "চৌদ্দ": 14, "পনেরো": 15, "পনের": 15, "ষোলো": 16, "ষোল": 16, "সতেরো": 17, "সতের": 17,
    "আঠারো": 18, "আঠার": 18, "উনিশ": 19, "বিশ": 20, "কুড়ি": 20, "কুড়ি": 20,
    "একুশ": 21, "বাইশ": 22, "তেইশ": 23, "চব্বিশ": 24, "পঁচিশ": 25, "পচিশ": 25,
    "ছাব্বিশ": 26, "সাতাশ": 27, "আটাশ": 28, "উনত্রিশ": 29, "ত্রিশ": 30, "তিরিশ": 30,
    "একত্রিশ": 31, "বত্রিশ": 32, "তেত্রিশ": 33, "চৌত্রিশ": 34, "পঁয়ত্রিশ": 35, "পঁয়ত্রিশ": 35, "পয়ত্রিশ": 35,
    "ছত্রিশ": 36, "সাঁইত্রিশ": 37, "আটত্রিশ": 38, "উনচল্লিশ": 39, "চল্লিশ": 40,
    "একচল্লিশ": 41, "বিয়াল্লিশ": 42, "বিয়াল্লিশ": 42, "তেতাল্লিশ": 43, "চুয়াল্লিশ": 44, "চুয়াল্লিশ": 44,
    "পঁয়তাল্লিশ": 45, "পঁয়তাল্লিশ": 45, "পয়তাল্লিশ": 45, "ছেচল্লিশ": 46, "সাতচল্লিশ": 47,
    "আটচল্লিশ": 48, "উনপঞ্চাশ": 49, "পঞ্চাশ": 50, "একান্ন": 51, "বাহান্ন": 52, "তিপ্পান্ন": 53,
    "চুয়ান্ন": 54, "চুয়ান্ন": 54, "পঞ্চান্ন": 55, "ছাপ্পান্ন": 56, "সাতান্ন": 57, "আটান্ন": 58,
    "উনষাট": 59, "ষাট": 60, "একষট্টি": 61, "বাষট্টি": 62, "তেষট্টি": 63, "চৌষট্টি": 64,
    "পঁয়ষট্টি": 65, "পঁয়ষট্টি": 65, "ছেষট্টি": 66, "সাতষট্টি": 67, "আটষট্টি": 68, "উনসত্তর": 69,
    "সত্তর": 70, "একাত্তর": 71, "বাহাত্তর": 72, "তিয়াত্তর": 73, "তিয়াত্তর": 73, "চুয়াত্তর": 74, "চুয়াত্তর": 74,
    "পঁচাত্তর": 75, "পচাত্তর": 75, "ছিয়াত্তর": 76, "ছিয়াত্তর": 76, "সাতাত্তর": 77, "আটাত্তর": 78, "উনআশি": 79,
    "আশি": 80, "একাশি": 81, "বিরাশি": 82, "তিরাশি": 83, "চুরাশি": 84, "পঁচাশি": 85, "পচাশি": 85,
    "ছিয়াশি": 86, "ছিয়াশি": 86, "সাতাশি": 87, "আটাশি": 88, "উননব্বই": 89,
    "নব্বই": 90, "একানব্বই": 91, "বিরানব্বই": 92, "তিরানব্বই": 93, "চুরানব্বই": 94,
    "পঁচানব্বই": 95, "পচানব্বই": 95, "ছিয়ানব্বই": 96, "ছিয়ানব্বই": 96, "সাতানব্বই": 97, "আটানব্বই": 98, "নিরানব্বই": 99,
    "দেড়": 1.5, "দেড়": 1.5, "আড়াই": 2.5, "আড়াই": 2.5,
    "একশ": 100, "একশো": 100, "দুইশ": 200, "দুশ": 200, "দুইশো": 200, "দুশো": 200,
    "তিনশ": 300, "তিনশো": 300, "চারশ": 400, "চারশো": 400, "পাঁচশ": 500, "পাচশ": 500, "পাঁচশো": 500,
    "ছয়শ": 600, "ছয়শ": 600, "ছয়শো": 600, "সাতশ": 700, "সাতশো": 700,
    "আটশ": 800, "আটশো": 800, "নয়শ": 900, "নয়শ": 900, "নয়শো": 900,
}


_BN_NUM_MULTS = {"শ": 100, "শত": 100, "শো": 100, "হাজার": 1000, "লাখ": 100000, "লক্ষ": 100000, "কোটি": 10000000}


_BN_FRAC_PREFIX = {"সাড়ে": 0.5, "সাড়ে": 0.5, "সোয়া": 0.25, "সোয়া": 0.25, "পৌনে": -0.25}


def _extract_bn_word_numbers(text: str) -> set:
    """Parse spoken Bengali number phrases (e.g. 'আট হাজার' -> 8000, 'সাড়ে চার হাজার' -> 4500)."""
    norm = unicodedata.normalize("NFC", str(text or ""))
    tokens = re.findall(r"[\u0980-\u09FF]+|\d+(?:\.\d+)?", norm)
    out = set()
    total = 0.0
    cur = 0.0
    pending_frac = 0.0
    in_num = False

    def _flush():
        nonlocal total, cur, pending_frac, in_num
        if in_num:
            val = total + cur
            if val > 0:
                out.add(float(round(val, 4)))
        total = 0.0
        cur = 0.0
        pending_frac = 0.0
        in_num = False

    for tok in tokens:
        if tok in _BN_FRAC_PREFIX:
            pending_frac = _BN_FRAC_PREFIX[tok]
            in_num = True
            continue
        if tok in _BN_NUM_WORDS:
            v = float(_BN_NUM_WORDS[tok])
            if pending_frac != 0.0:
                if v >= 100:
                    cur += v + pending_frac * 100.0
                else:
                    cur += v + pending_frac
                pending_frac = 0.0
            else:
                cur += v
            in_num = True
            continue
        if tok in _BN_NUM_MULTS:
            m = float(_BN_NUM_MULTS[tok])
            base = cur if cur > 0 else 1.0
            if pending_frac != 0.0:
                base += pending_frac
                pending_frac = 0.0
            total += base * m
            cur = 0.0
            in_num = True
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            # Keep numeric token as current base in case followed by 'হাজার'/'লাখ' (e.g. '8 হাজার')
            if in_num and (total > 0 or cur > 0):
                _flush()
            cur = float(tok)
            if pending_frac != 0.0:
                cur += pending_frac
                pending_frac = 0.0
            in_num = True
            continue
        _flush()
    _flush()
    return out


def _extract_ascii_numbers(text: str) -> set:
    """Extract numeric values (digits, Bengali digits, commas, and spoken Bengali number words) from text."""
    clean = re.sub(r"\[লাইভ তথ্য:[^\]]*\]", " ", str(text or ""))
    clean = clean.translate(BN_TO_EN_DIGITS)
    clean = re.sub(r"(?<=\d),(?=\d)", "", clean)
    out = set()
    for m in re.findall(r"\d+(?:\.\d+)?", clean):
        try:
            out.add(float(m))
        except ValueError:
            pass
    out.update(_extract_bn_word_numbers(clean))
    return out


def _num_in_set(val: float, num_set: set) -> bool:
    """Return True when float val matches any extracted number within tiny tolerance."""
    return any(abs(val - n) <= max(0.01, 1e-4 * abs(n)) for n in num_set)


def _is_ungrounded_reconcile_query(user_text: str) -> Optional[str]:
    """Block reconcile_customer_daily_sales on read-only / numberless queries."""
    txt = str(user_text or "").strip()
    nums = _extract_ascii_numbers(txt)
    if not nums:
        return "ইউজারের মেসেজে কোনো ডিমের সংখ্যা নেই; এটি শুধু জানার প্রশ্ন — reconcile_customer_daily_sales নয়, list_sales দিয়ে তথ্য দেখুন।"
    readonly_q = bool(re.search(r"(কতটি\s*বিক্রি|কোনটি\s*কত|শুধুমাত্র\s*জিজ্ঞাসা|শুধু\s*জিজ্ঞাসা|কয়টি\s*বিক্রি|কতগুলো\s*বিক্রি)", txt))
    write_cue = bool(re.search(r"(অ্যাড|এ্যাড|এড|এন্ট্রি|সেভ|তৈরি|লিখে\s*দাও|বিয়োগ\s*করে|বাদ\s*দিয়ে|নিছে|বিক্রি\s*করেছি)", txt))
    if readonly_q and not write_cue:
        return "এটি শুধু হিসাব জানার প্রশ্ন; reconcile_customer_daily_sales নয়, list_sales দিয়ে তথ্য দেখুন।"
    return None


def _guard_entity_call(
    tool_name: str,
    raw_args: Dict[str, Any],
    norm_args: Dict[str, Any],
    mcp_url: str,
    api_key: str,
    user_context_text: str = "",
    current_user_text: str = "",
    prior_obs_balances: Optional[set] = None,
    prior_suppliers: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Enforce zero-duplicate creation, write-grounding safety shields, and wrong-tool guards."""
    if tool_name == "update_customer" and isinstance(raw_args, dict):
        bad_keys = [k for k in ("payment_received", "paid_amount", "amount", "collection_amount") if raw_args.get(k) is not None]
        if bad_keys:
            return {
                "ok": False,
                "is_error": True,
                "data": {
                    "error_type": "wrong_tool_for_payment",
                    "message": f"update_customer does not accept {bad_keys}. Use create_collection for customer due payment.",
                },
                "error": "বকেয়া আদায় এন্ট্রি করতে update_customer নয়, create_collection ব্যবহার করুন।",
            }
        return None

    # Guard I: block create_collection when user is recording an expense mentioning a customer
    # (e.g. "খোকনের ট্রে ভাড়া এর জন্য ৫০ টাকা দিয়েছি" -> list_expense_categories + create_expense, NOT create_collection!)
    if tool_name == "create_collection" and isinstance(norm_args, dict):
        ctx_cur = unicodedata.normalize("NFC", str(current_user_text or user_context_text or ""))
        expense_purpose = bool(
            re.search(
                r"(ট্রে\s*(?:ভাড়া|ভাড়া)|ভ্যান\s*(?:ভাড়া|ভাড়া)|রিকশা\s*(?:ভাড়া|ভাড়া)|অটো\s*(?:ভাড়া|ভাড়া)|গা(?:ড়ি|ড়ি)\s*(?:ভাড়া|ভাড়া)|ভাড়া|ভাড়া|লেবার|কুলি|নাস্তা|খরচ|পলি\s*ব্যাগ|কারেন্ট\s*বিল|খাবার|vara|khoroch|expense)",
                ctx_cur,
                re.I,
            )
        )
        first_person_spend = bool(
            re.search(
                r"(দিয়েছি|দিয়েছি|দিছি|দিলাম|খরচ|ব্যয়|ব্যয়|পেমেন্ট\s*করেছি)",
                ctx_cur,
                re.I,
            )
        )
        explicit_customer_gave = bool(
            re.search(r"(কালেকশন|দিয়েছে|দিয়েছে|জমা\s*দিয়েছে|জমা\s*দিয়েছে|collection)", ctx_cur, re.I)
        )
        if expense_purpose and first_person_spend and not explicit_customer_gave:
            return {
                "ok": False,
                "is_error": True,
                "data": {
                    "error_type": "expense_not_collection",
                    "suggested_tool": "list_expense_categories",
                },
                "error": (
                    "এটি খরচের এন্ট্রি (ভাড়া/খরচ বাবদ টাকা দেওয়া হয়েছে), কাস্টমারের কালেকশন নয়! "
                    "create_collection ব্যবহার করবেন না — প্রথমে list_expense_categories কল করে তারপর "
                    "সঠিক ক্যাটাগরি ও বর্ণনাসহ create_expense ব্যবহার করুন।"
                ),
            }

    # Guard E: block create_collection when paying an active supplier whose name contains the customer prefix
    # (e.g. "ইমন ডিমের আড়ৎ থেকে ১৮০ লাল ডিম কিনো ... তাকে পেমেন্ট কর ৩,০৬,০০০ টাকা" -> create_supplier_payment)
    if tool_name == "create_collection" and isinstance(norm_args, dict):
        ctx_txt = str(current_user_text or user_context_text or "")
        if is_explicit_single_cash_out_with_reason(ctx_txt):
            return {
                "ok": False,
                "is_error": True,
                "data": {
                    "error_type": "cash_out_not_collection",
                    "suggested_tool": "create_cash_out",
                },
                "error": (
                    "ইউজার কাস্টমারের কালেকশন চাননি — এটি একটি একক ক্যাশ আউট অনুরোধ! "
                    "create_collection বা plan ব্যবহার না করে রিজনের সম্পূর্ণ বিবরণসহ সরাসরি একবার create_cash_out(amount=..., reason=...) কল করুন।"
                ),
            }
        cust_q = str(norm_args.get("customer") or "").strip()
        cust_orth = _norm_bn_orth(cust_q)
        explicit_col_cue = bool(
            re.search(
                r"(কাস্টমার|\bCUST-\d+\b|কালেকশন|দিয়েছে|দিয়েছে|দিছে|জমা\s*দি|collection)",
                ctx_txt,
                re.I,
            )
        )
        supp_pay_cue = bool(
            re.search(
                r"(পেমেন্ট\s*কর|পেমেন্ট\s*দাও|টাকা\s*দাও|পরিশোধ|সাপ্লা[ইয়য]|আড়ৎ|আড়ৎ|কিনো|কিনে|কিনলাম|ক্রয়|ক্রয়|supplier\s*payment)",
                ctx_txt,
                re.I,
            )
        )
        if cust_orth and not explicit_col_cue:
            cand_supps = [str(s).strip() for s in (prior_suppliers or []) if str(s).strip()]
            if not cand_supps and supp_pay_cue and mcp_url and api_key:
                try:
                    ctx_orth = _norm_bn_orth(ctx_txt)
                    for s in get_live_catalog(mcp_url, api_key).get("suppliers", []):
                        sn = str(s.get("name") or "").strip()
                        so = _norm_bn_orth(sn)
                        if len(so) >= 4 and so in ctx_orth:
                            cand_supps.append(sn)
                except Exception:
                    pass
            matched_supp_name = next(
                (
                    sn for sn in cand_supps
                    if cust_orth in _norm_bn_orth(sn) and len(_norm_bn_orth(sn)) > len(cust_orth)
                ),
                None,
            )
            if matched_supp_name and (prior_suppliers or supp_pay_cue):
                return {
                    "ok": False,
                    "is_error": True,
                    "data": {
                        "error_type": "supplier_payment_not_collection",
                        "suggested_tool": "create_supplier_payment",
                        "supplier": matched_supp_name,
                    },
                    "error": (
                        f"এই পেমেন্টটি সাপ্লায়ার \"{matched_supp_name}\"-কে দেওয়ার নির্দেশ — "
                        f"কাস্টমার \"{cust_q}\"-এর create_collection নয়। "
                        f"create_supplier_payment টুল ব্যবহার করুন (supplier=\"{matched_supp_name}\")।"
                    ),
                }

    # Guard: block create_sale when unit_price AND total_price are missing (prevent stale 0/catalog write)
    if tool_name == "create_sale" and isinstance(norm_args, dict):
        ctx_txt = str(current_user_text or user_context_text or "")
        explicit_default_rate = bool(
            re.search(r"(?:আগের\s*দাম|দাম\s*যা\s*আছে|রেগুলার\s*দাম|ক্যাটালগ\s*দাম|default\s*price)", ctx_txt, re.I)
        )
        items = norm_args.get("items") or []
        if not explicit_default_rate and isinstance(items, list):
            for it in items:
                if not isinstance(it, dict):
                    continue
                up = _to_float_or_none(it.get("unit_price")) or 0.0
                tp = _to_float_or_none(it.get("total_price")) or 0.0
                if up <= 0.0 and tp <= 0.0:
                    pname = it.get("product") or "ডিম"
                    return {
                        "ok": False,
                        "is_error": True,
                        "data": {"error_type": "missing_sale_price"},
                        "error": (
                            f"'{pname}' বিক্রির একক দর বা মোট টাকা উল্লেখ করা হয়নি। "
                            "দয়া করে দর অথবা মোট টাকার পরিমাণ ইউজারকে জিজ্ঞাসা করুন।"
                        ),
                    }

    # Guard: block add_cash_sale_remainder when neither total_amount nor remainder_unit_price is provided
    if tool_name == "add_cash_sale_remainder" and isinstance(norm_args, dict):
        tq = _to_float_or_none(norm_args.get("total_quantity")) or 0.0
        ta = _to_float_or_none(norm_args.get("total_amount"))
        rp = _to_float_or_none(norm_args.get("remainder_unit_price"))
        rem_prod = str(norm_args.get("remainder_product") or "").strip()
        if tq <= 0 or not rem_prod or (ta is None and rp is None):
            return {
                "ok": False,
                "is_error": True,
                "data": {"error_type": "incomplete_cash_sale_remainder"},
                "error": (
                    "দৈনিক নগদ বিক্রি হিসাব করার জন্য মোট পিস, অবশিষ্ট ডিমের নাম এবং মোট বিক্রির টাকা বা দর প্রয়োজন — ইউজারকে জিজ্ঞাসা করুন।"
                ),
            }

    # Guard B: block create_collection amounts fabricated outside original user message (unless explicit full-due clear)
    if tool_name == "create_collection" and isinstance(norm_args, dict) and user_context_text.strip():
        amt_val = _to_float_or_none(norm_args.get("amount"))
        if amt_val is not None and not bool(norm_args.get("pay_full_due")):
            nums_user = _extract_ascii_numbers(user_context_text)
            clear_kw = bool(re.search(
                r"(সম্পূর্ণ|সব\s*বাকি|পুরো\s*বাকি|ফুল\s*ক্লিয়ার|সব\s*টাকা\s*ক্লিয়ার|ক্লিয়ার\s*করে|clear|full\s*due)",
                user_context_text,
                re.I,
            ))
            bals = prior_obs_balances or set()
            if not _num_in_set(amt_val, nums_user) and not (clear_kw and _num_in_set(amt_val, bals)):
                return {
                    "ok": False,
                    "is_error": True,
                    "data": {"error_type": "ungrounded_collection_amount"},
                    "error": f"ইউজারের মেসেজে {amt_val:g} টাকা কালেকশনের উল্লেখ নেই — কোনো অনুমান বা বাকি সংখ্যা দিয়ে কালেকশন তৈরি করবেন না।",
                }

    # Guard C: block absurd per-unit egg price when bundle total was stuffed into unit_price
    if tool_name in ("create_sale", "create_purchase") and isinstance(norm_args, dict):
        for it in norm_args.get("items") or []:
            if isinstance(it, dict) and str(it.get("pricing_mode") or "").lower() == "unit_price":
                q_v = _to_float_or_none(it.get("quantity")) or 0.0
                u_v = _to_float_or_none(it.get("unit_price")) or 0.0
                if q_v >= 20 and u_v >= 100 and (q_v * u_v) >= 200000:
                    return {
                        "ok": False,
                        "is_error": True,
                        "data": {"error_type": "absurd_unit_price"},
                        "error": f"unit_price={u_v:g} অবাস্তব বেশি (মোট {q_v * u_v:,.0f}); এটি মোট দাম হলে pricing_mode='total_price' ও total_price ব্যবহার করুন।",
                    }

    # Guard D: block catalog product names treated as customer names (e.g. "সাদা ডিম")
    if tool_name in ("get_customer_ledger", "search_customers", "create_customer") and isinstance(norm_args, dict):
        qname = str(norm_args.get("customer") or norm_args.get("search") or norm_args.get("name") or "").strip()
        qnorm = _norm_bn_orth(qname)
        if qnorm and mcp_url and api_key:
            try:
                cat = get_live_catalog(mcp_url, api_key)
                is_prod = any(
                    _norm_bn_orth(p.get("name") or "") == qnorm
                    for p in cat.get("products", [])
                    if isinstance(p, dict) and str(p.get("status") or "active").lower() == "active"
                )
                is_cust = any(
                    qnorm == _norm_bn_orth(c.get("name") or "") or qnorm in _norm_bn_orth(c.get("name") or "")
                    for c in cat.get("customers", [])
                    if isinstance(c, dict) and str(c.get("status") or "active").lower() == "active"
                )
                if is_prod and not is_cust:
                    return {
                        "ok": False,
                        "is_error": True,
                        "data": {"error_type": "product_not_customer"},
                        "error": f"'{qname}' একটি পণ্যের নাম, কাস্টমার নয়।",
                    }
                # Guard G: block get_customer_ledger when exact name belongs to an active supplier (not a customer)
                if tool_name == "get_customer_ledger":
                    is_exact_cust = any(
                        qnorm == _norm_bn_orth(c.get("name") or "")
                        for c in cat.get("customers", [])
                        if isinstance(c, dict) and str(c.get("status") or "active").lower() == "active"
                    )
                    matched_sup = next(
                        (
                            str(s.get("name") or "").strip()
                            for s in cat.get("suppliers", [])
                            if isinstance(s, dict)
                            and str(s.get("status") or "active").lower() == "active"
                            and qnorm == _norm_bn_orth(s.get("name") or "")
                        ),
                        None,
                    )
                    if matched_sup and not is_exact_cust:
                        return {
                            "ok": False,
                            "is_error": True,
                            "data": {
                                "error_type": "supplier_not_customer",
                                "suggested_tool": "get_supplier_ledger",
                                "supplier": matched_sup,
                            },
                            "error": (
                                f"'{matched_sup}' একজন সাপ্লায়ার, কাস্টমার নয় — "
                                f"এর বাকি বা লেজার দেখতে get_supplier_ledger (supplier=\"{matched_sup}\") ব্যবহার করুন।"
                            ),
                        }
            except Exception:
                pass

    # Guard K: block list_cash_outs / get_cash_out_report when user explicitly asks about business expenses
    # (e.g. "আজকে কত খরচ হয়েছে?" -> list_expenses / get_expense_report, NEVER list_cash_outs!)
    if tool_name in ("list_cash_outs", "get_cash_out_report"):
        ctx_txt = str(current_user_text or user_context_text or "")
        asks_expense = bool(
            re.search(
                r"(খরচ|ব্যয়|ব্যয়|ভাড়া|ভাড়া|নাস্তা|কারেন্ট\s*বিল|বেতন|khoroch|expense|vara)",
                ctx_txt,
                re.I,
            )
        )
        asks_cashout = bool(
            re.search(
                r"(ক্যাশ\s*আউট|ক্যাশআউট|cash[\s_-]*out|মালিক\s*নিল|ব্যাংকে\s*জমা|বাসায়\s*পাঠা)",
                ctx_txt,
                re.I,
            )
        )
        if asks_expense and not asks_cashout:
            return {
                "ok": False,
                "is_error": True,
                "data": {
                    "error_type": "expense_not_cash_out",
                    "suggested_tool": "list_expenses",
                },
                "error": (
                    "ইউজার দোকানের খরচ (expense) জানতে চেয়েছেন, ক্যাশ আউট (cash_out) নয়! "
                    "list_cash_outs বা get_cash_out_report ব্যবহার না করে সরাসরি list_expenses বা get_expense_report কল করুন।"
                ),
            }

    dup_cfg = {
        "create_customer": ("search_customers", "customer", "customer_code"),
        "create_product": ("search_products", "product", "product_code"),
        "create_supplier": ("search_suppliers", "supplier", "supplier_code"),
        "create_expense_category": ("list_expense_categories", "category", "id"),
    }.get(tool_name)
    if not dup_cfg or not isinstance(norm_args, dict):
        return None

    search_tool, entity_key, code_field = dup_cfg
    name = str(norm_args.get("name") or "").strip()
    if not name:
        return None

    search_args = {"size": 100} if search_tool == "list_expense_categories" else {"search": name, "size": 25}
    sres = call_mcp(search_tool, search_args, mcp_url, api_key)
    if not sres.get("ok") or not isinstance(sres.get("data"), dict):
        return None

    items = [it for it in (sres["data"].get("items") or []) if isinstance(it, dict)]
    target_norm = _norm_bn_orth(name)
    matches = [
        it for it in items
        if _norm_bn_orth(it.get("name") or "") == target_norm
        and str(it.get("status") or "active").lower() == "active"
    ]
    if not matches:
        return None

    if tool_name == "create_customer" and norm_args.get("physical_page_number"):
        req_pg = str(norm_args["physical_page_number"]).strip()
        if not any(str(m.get("physical_page_number") or "").strip() == req_pg for m in matches):
            return None

    if len(matches) == 1:
        existing = matches[0]
        code_val = existing.get(code_field) or existing.get("id") or ""
        return {
            "ok": True,
            "is_error": False,
            "already_exists": True,
            "data": {
                entity_key: existing,
                "already_exists": True,
                "message": f"Record '{name}' already exists ({code_val}); reuse it instead of creating a duplicate.",
            },
            "error": None,
        }

    return {
        "ok": False,
        "is_error": True,
        "data": {
            "error_type": "duplicate_exists",
            "candidates": matches[:8],
            "message": f"Multiple active records already match '{name}'. Ask the user which {code_field} to use.",
        },
        "error": f"'{name}' নামে আগে থেকেই একাধিক রেকর্ড আছে — সঠিক কোড নির্বাচন করুন।",
    }
