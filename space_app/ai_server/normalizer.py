"""Bengali transliteration, inflection stripping, and live-DB argument normalization."""

import copy
import datetime
import difflib
import re
import secrets
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    BN_CHAR_RE,
    BN_CONSONANT_MAP,
    BN_INDEP_VOWEL_MAP,
    BN_MATRA_MAP,
    BN_TO_EN_DIGITS,
    PAGE_REF_RE,
    PRODUCT_SYNONYM_GROUPS,
    TEST_FIXTURE_NAME_RE,
)
from .mcp_client import _get_business_today_date, get_live_catalog

def _strip_noise_latin(s: str) -> str:
    """Lowercase ASCII alphanumeric normalization."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _consonant_skeleton(s: str) -> str:
    """Reduce vowels so slight transliteration variants match reliably."""
    low = re.sub(r"[^a-z]", "", s.lower())
    if not low:
        return ""
    return low[0] + re.sub(r"[aeiouyh]", "", low[1:])


def transliterate_bn_to_latin(text: str) -> str:
    """Convert Bengali script tokens to approximate Latin phonetics."""
    txt = text.translate(BN_TO_EN_DIGITS).strip()
    out: List[str] = []
    n = len(txt)
    for i, ch in enumerate(txt):
        if ch in BN_CONSONANT_MAP:
            out.append(BN_CONSONANT_MAP[ch])
            next_ch = txt[i + 1] if i + 1 < n else ""
            if (
                next_ch in BN_CONSONANT_MAP
                and next_ch != "্"
                and ch not in ("ং", "ঃ", "ঁ")
            ):
                out.append("a")
        elif ch in BN_MATRA_MAP:
            out.append(BN_MATRA_MAP[ch])
        elif ch in BN_INDEP_VOWEL_MAP:
            out.append(BN_INDEP_VOWEL_MAP[ch])
        elif ch == "্":
            continue
        elif ch.isascii():
            out.append(ch.lower())
        elif ch.isspace():
            out.append(" ")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _strip_bn_inflection(text: str) -> List[str]:
    """Return NFC-normalized text followed by Bengali possessive/case stems."""
    clean = unicodedata.normalize("NFC", str(text or "").strip())
    out: List[str] = [clean] if clean else []
    if not clean or not BN_CHAR_RE.search(clean):
        return out
    for pat in (
        r"[-\s]+(?:এর|কে|তে|দের)$",
        r"(?:য়ের|ের|দের|কে|তে)$",
        r"(?<=[াুূেৈোৌয়])\u09b0$",
    ):
        stem = re.sub(pat, "", clean).strip()
        if stem and len(stem) >= 2 and stem not in out:
            out.append(stem)
    return out


def _direct_customer_match(ref: str, customers: List[Dict[str, Any]]) -> Optional[str]:
    """Check exact ID, code, page number, NFC substring, or Bengali inflection stem match."""
    clean = unicodedata.normalize("NFC", str(ref or "").strip())
    if not clean:
        return None
    ascii_clean = clean.translate(BN_TO_EN_DIGITS).strip()
    page_m = PAGE_REF_RE.match(ascii_clean)
    if page_m:
        page_num = page_m.group(1)
        for c in customers:
            if str(c.get("physical_page_number") or "").strip() == page_num:
                return f"page {page_num}" if BN_CHAR_RE.search(clean) else clean
        if BN_CHAR_RE.search(clean):
            return f"page {page_num}"

    low = ascii_clean.lower()
    code_m = re.search(r"\b(cust-\d+)\b", low, re.I)
    if code_m:
        target_code = code_m.group(1).lower()
        for c in customers:
            if str(c.get("customer_code") or "").lower() == target_code:
                return str(c.get("customer_code") or code_m.group(1)).strip().upper()

    for c in customers:
        if str(c.get("id") or "").lower() == low:
            return clean
        if str(c.get("customer_code") or "").lower() == low:
            return str(c.get("customer_code")).strip().upper()
        cname_nfc = unicodedata.normalize("NFC", str(c.get("name") or "").strip())
        if cname_nfc.lower() == low:
            return cname_nfc

    sub_matches = [
        c for c in customers
        if low and low in unicodedata.normalize("NFC", str(c.get("name") or "")).lower()
    ]
    if sub_matches:
        return clean

    for stem in _strip_bn_inflection(clean)[1:]:
        s_low = stem.lower()
        exact_stem = [
            c for c in customers
            if unicodedata.normalize("NFC", str(c.get("name") or "").strip()).lower() == s_low
        ]
        if len(exact_stem) == 1:
            return unicodedata.normalize("NFC", str(exact_stem[0].get("name") or stem).strip())
        if exact_stem:
            return stem
        stem_subs = [
            c for c in customers
            if s_low in unicodedata.normalize("NFC", str(c.get("name") or "")).lower()
        ]
        if stem_subs:
            return stem
    return None


def resolve_customer_alias(
    ref: str, customers: List[Dict[str, Any]], notes: List[str]
) -> str:
    """Resolve customer lookups (page/phonetic/Banglish) without ever affecting create_customer."""
    clean = str(ref or "").strip()
    if not clean or not customers:
        return clean

    direct = _direct_customer_match(clean, customers)
    if direct is not None:
        if direct != clean:
            notes.append(f"{clean} -> {direct}")
        return direct

    has_bn = bool(BN_CHAR_RE.search(clean))
    latin_query = transliterate_bn_to_latin(clean) if has_bn else clean.lower()
    latin_query_clean = re.sub(
        r"\b(er|r|bhai|vai|store|traders|enterprise|customer|kustomar|kustomer)\b",
        "",
        latin_query,
    ).strip()
    q_norm = _strip_noise_latin(latin_query_clean or latin_query)
    if not q_norm:
        return clean

    active_custs: List[Tuple[str, str, str]] = []
    for c in customers:
        if str(c.get("status") or "active") != "active":
            continue
        cname = str(c.get("name") or "").strip()
        if not cname or TEST_FIXTURE_NAME_RE.search(cname):
            continue
        cname_latin = transliterate_bn_to_latin(cname) if BN_CHAR_RE.search(cname) else cname.lower()
        cname_norm = _strip_noise_latin(cname_latin)
        if cname_norm:
            active_custs.append((cname, cname_latin, cname_norm))

    # Prefer unique exact full-name transliteration match (e.g. "Baten" / "Baten er" -> "বাতেন")
    exact_full = [cname for cname, _clat, cnorm in active_custs if cnorm == q_norm]
    if len(exact_full) == 1:
        notes.append(f"{clean} -> {exact_full[0]}")
        return exact_full[0]

    q_skel = _consonant_skeleton(latin_query_clean or latin_query)
    scored: List[Tuple[float, float, str]] = []
    for cname, cname_latin, cname_norm in active_custs:
        cand_parts: List[Tuple[str, float]] = [(cname_norm, 1.0)]
        for tok in cname_latin.split():
            tnorm = _strip_noise_latin(tok)
            if len(tnorm) >= 3 and tnorm != cname_norm:
                cand_parts.append((tnorm, 0.92))
        best_s = 0.0
        best_ratio = 0.0
        for part, weight in cand_parts:
            ratio = difflib.SequenceMatcher(None, q_norm, part).ratio()
            skel_part = _consonant_skeleton(part)
            skel_ratio = (
                difflib.SequenceMatcher(None, q_skel, skel_part).ratio()
                if q_skel and skel_part
                else 0.0
            )
            combined = weight * (0.6 * ratio + 0.4 * skel_ratio)
            if combined > best_s:
                best_s = combined
                best_ratio = ratio
        scored.append((best_s, best_ratio, cname))

    if not scored:
        return clean
    scored.sort(key=lambda x: x[0], reverse=True)
    top_score, top_ratio, top_name = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    min_gap = 0.06 if top_score >= 0.99 else 0.12

    if top_score >= 0.80 and top_ratio >= 0.78 and (top_score - second_score) >= min_gap:
        notes.append(f"{clean} -> {top_name}")
        return top_name
    return clean


def _direct_supplier_match(ref: str, suppliers: List[Dict[str, Any]]) -> Optional[str]:
    """Match explicit SUP-xxxxx codes, NFC orthography, exact/substring, or Bengali inflection stems.

    Always returns the verbatim DB-stored name (preserving exact NFC/NFD codepoints for Postgres ILIKE).
    """
    raw_clean = str(ref or "").strip()
    clean = unicodedata.normalize("NFC", raw_clean)
    if not clean or not suppliers:
        return None

    m_code = re.search(r"\b(SUPP?-[A-Z0-9\-]+)\b", clean.translate(BN_TO_EN_DIGITS), re.I)
    if m_code:
        target_code = m_code.group(1).upper()
        for s in suppliers:
            if str(s.get("supplier_code") or "").upper() == target_code:
                return str(s.get("supplier_code") or target_code).strip()

    low = clean.lower()
    orth = _norm_bn_orth(clean)
    exact_matches = [
        s for s in suppliers
        if unicodedata.normalize("NFC", str(s.get("name") or "").strip()).lower() == low
        or _norm_bn_orth(str(s.get("name") or "")) == orth
    ]
    if len(exact_matches) == 1:
        return str(exact_matches[0].get("name") or raw_clean).strip()
    if exact_matches:
        return raw_clean

    sub_matches = [
        s for s in suppliers
        if low and (
            low in unicodedata.normalize("NFC", str(s.get("name") or "")).lower()
            or (orth and orth in _norm_bn_orth(str(s.get("name") or "")))
        )
    ]
    if len(sub_matches) == 1:
        return str(sub_matches[0].get("name") or raw_clean).strip()
    if sub_matches:
        return raw_clean

    for stem in _strip_bn_inflection(clean)[1:]:
        s_low = stem.lower()
        s_orth = _norm_bn_orth(stem)
        exact_stem = [
            s for s in suppliers
            if unicodedata.normalize("NFC", str(s.get("name") or "").strip()).lower() == s_low
            or _norm_bn_orth(str(s.get("name") or "")) == s_orth
        ]
        if len(exact_stem) == 1:
            return str(exact_stem[0].get("name") or stem).strip()
        if exact_stem:
            return stem
        stem_subs = [
            s for s in suppliers
            if s_low in unicodedata.normalize("NFC", str(s.get("name") or "")).lower()
            or (s_orth and s_orth in _norm_bn_orth(str(s.get("name") or "")))
        ]
        if len(stem_subs) == 1:
            return str(stem_subs[0].get("name") or stem).strip()
        if stem_subs:
            return stem
    return None


def resolve_supplier_alias(
    ref: str, suppliers: List[Dict[str, Any]], notes: List[str]
) -> str:
    """Resolve supplier lookups (code, Bengali spelling typos like আড়ড->আড়ৎ, Banglish) safely."""
    raw_clean = str(ref or "").strip()
    clean = unicodedata.normalize("NFC", raw_clean)
    if not clean or not suppliers:
        return raw_clean

    direct = _direct_supplier_match(raw_clean, suppliers)
    if direct is not None:
        if direct != raw_clean:
            notes.append(f"{raw_clean} -> {direct}")
        return direct

    has_bn = bool(BN_CHAR_RE.search(clean))
    q_orth = _norm_bn_orth(clean)
    latin_query = transliterate_bn_to_latin(clean) if has_bn else clean.lower()
    latin_query_clean = re.sub(
        r"\b(er|r|bhai|vai|store|traders|enterprise|supplier|saplayer|saplaiyar)\b",
        "",
        latin_query,
    ).strip()
    q_norm = _strip_noise_latin(latin_query_clean or latin_query)
    if not q_norm and not q_orth:
        return raw_clean

    active_supps: List[Tuple[str, str, str, str]] = []
    for s in suppliers:
        if str(s.get("status") or "active").lower() != "active":
            continue
        raw_sname = str(s.get("name") or "").strip()
        sname_nfc = unicodedata.normalize("NFC", raw_sname)
        if not raw_sname or TEST_FIXTURE_NAME_RE.search(sname_nfc):
            continue
        sname_latin = transliterate_bn_to_latin(sname_nfc) if BN_CHAR_RE.search(sname_nfc) else sname_nfc.lower()
        sname_norm = _strip_noise_latin(sname_latin)
        sname_orth = _norm_bn_orth(sname_nfc)
        if sname_norm or sname_orth:
            active_supps.append((raw_sname, sname_latin, sname_norm, sname_orth))

    exact_full = [sname for sname, _slat, snorm, _sorth in active_supps if q_norm and snorm == q_norm]
    if len(exact_full) == 1:
        notes.append(f"{clean} -> {exact_full[0]}")
        return exact_full[0]

    q_skel = _consonant_skeleton(latin_query_clean or latin_query)
    scored: List[Tuple[float, float, str]] = []
    for sname, sname_latin, sname_norm, sname_orth in active_supps:
        orth_ratio = (
            difflib.SequenceMatcher(None, q_orth, sname_orth).ratio()
            if has_bn and q_orth and sname_orth
            else 0.0
        )
        cand_parts: List[Tuple[str, float]] = [(sname_norm, 1.0)]
        for tok in sname_latin.split():
            tnorm = _strip_noise_latin(tok)
            if len(tnorm) >= 3 and tnorm != sname_norm:
                cand_parts.append((tnorm, 0.90))
        best_s = orth_ratio
        best_ratio = orth_ratio
        for part, weight in cand_parts:
            if not q_norm or not part:
                continue
            ratio = difflib.SequenceMatcher(None, q_norm, part).ratio()
            skel_part = _consonant_skeleton(part)
            skel_ratio = (
                difflib.SequenceMatcher(None, q_skel, skel_part).ratio()
                if q_skel and skel_part
                else 0.0
            )
            combined = weight * (0.6 * ratio + 0.4 * skel_ratio)
            if combined > best_s:
                best_s = combined
                best_ratio = max(best_ratio, ratio)
        scored.append((best_s, best_ratio, sname))

    if not scored:
        return clean
    scored.sort(key=lambda x: x[0], reverse=True)
    top_score, top_ratio, top_name = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    min_gap = 0.06 if top_score >= 0.95 else 0.10

    if top_score >= 0.76 and top_ratio >= 0.74 and (top_score - second_score) >= min_gap:
        notes.append(f"{clean} -> {top_name}")
        return top_name
    return clean


def _norm_bn_orth(text: str) -> str:
    """Normalize Unicode NFC, whitespace, and optional Bengali chandrabindu for matching."""
    nfc = unicodedata.normalize("NFC", str(text or ""))
    return re.sub(r"\s+", " ", nfc.replace("ঁ", "").strip().lower())


def _direct_product_match(ref: str, products: List[Dict[str, Any]]) -> bool:
    """Return True if ref matches an existing target DB product directly."""
    low = ref.strip().lower()
    norm_ref = _norm_bn_orth(ref)
    if not low:
        return False
    for p in products:
        if str(p.get("id") or "").lower() == low:
            return True
        if str(p.get("product_code") or "").lower() == low:
            return True
        pname = str(p.get("name") or "").strip().lower()
        if pname == low or _norm_bn_orth(pname) == norm_ref:
            return True
    return False


def resolve_product_alias(
    ref: str, products: List[Dict[str, Any]], notes: List[str]
) -> str:
    """Resolve existing product lookup synonyms when direct name isn't in DB."""
    clean = str(ref or "").strip()
    if not clean or not products:
        return clean

    norm_ref = _norm_bn_orth(clean)
    for p in products:
        pname = str(p.get("name") or "").strip()
        if _norm_bn_orth(pname) == norm_ref:
            if pname != clean:
                notes.append(f"{clean} -> {pname}")
            return pname

    if _direct_product_match(clean, products):
        return clean

    low_ref = clean.lower()
    active_prods = [p for p in products if str(p.get("status") or "active") == "active"]
    if not active_prods:
        active_prods = products

    for _group_name, group_tokens in PRODUCT_SYNONYM_GROUPS:
        if any(tok in low_ref for tok in group_tokens):
            matches = [
                p
                for p in active_prods
                if any(
                    tok in f"{p.get('name', '')} {p.get('category', '')}".lower()
                    for tok in group_tokens
                )
            ]
            if len(matches) == 1:
                chosen = str(matches[0]["name"])
                notes.append(f"{clean} -> {chosen}")
                return chosen

    return clean


def _normalize_item_pricing(it: Dict[str, Any]) -> None:
    """Keep pricing_mode and unit_price/total_price internally consistent for MCP backend."""
    if not isinstance(it, dict):
        return
    mode = str(it.get("pricing_mode") or "").strip().lower()
    if mode == "total_price" or (
        not mode and it.get("total_price") is not None and not float(it.get("unit_price") or 0.0)
    ):
        it["pricing_mode"] = "total_price"
        it["unit_price"] = 0.0


def _normalize_cash_payment_method(raw_pm: Any) -> str:
    """Coerce missing or invalid 'credit'/'বাকি' collection payment methods safely to 'cash'."""
    val = str(raw_pm or "").strip().lower()
    if not val or val in ("credit", "due", "unpaid", "বাকি", "বাকিতে", "নগদ", "baki", "nagad cash"):
        return "cash"
    if val in ("bkash", "বিকাশ", "nagad", "নগদ অ্যাপ", "rocket", "রকেট", "mobile", "mobile_wallet", "mfs"):
        return "mobile_wallet"
    if val in ("bank", "bank_transfer", "ব্যাংক", "transfer"):
        return "bank_transfer"
    if val in ("cheque", "check", "চেক"):
        return "cheque"
    if val in ("card", "কার্ড"):
        return "card"
    if val in ("cash", "bank_transfer", "cheque", "card", "mobile_wallet"):
        return val
    return "cash"


def _asks_about_today_only(text: str) -> bool:
    """Return True when the prompt explicitly asks about today only (not multi-day/yesterday)."""
    txt = str(text or "").strip()
    if not txt:
        return False
    if re.search(r"(গতকাল|গত\s*কাল|গত\s*দিন|আগের\s*দিন|পরশু|গত\s*সপ্তাহ|এই\s*মাস|গত\s*মাস|সব\s*দিন|আগের\s*সব|yesterday|last\s+week|this\s+month|\b20\d{2}-\d{2}-\d{2}\b)", txt, re.I):
        return False
    return bool(re.search(r"(আজকে|আজকের|\bআজ\b|today|ajke|ajker)", txt, re.I))


def _asks_about_yesterday_only(text: str) -> bool:
    """Return True when the prompt asks about yesterday ('গতকাল/কালকের/kalker/yesterday')."""
    txt = str(text or "").strip()
    if not txt:
        return False
    if re.search(r"(\b20\d{2}-\d{2}-\d{2}\b|গত\s*সপ্তাহ|এই\s*মাস|গত\s*মাস|সব\s*দিন)", txt, re.I):
        return False
    return bool(
        re.search(
            r"(গতকাল|গত\s*কাল|গত\s*দিন|গতদিন|আগের\s*দিন|কালকের|কালকে|yesterday|gotokal|gotokaler|kalker|kalke)",
            txt,
            re.I,
        )
    )


def _resolve_relative_date_str(raw_val: Any, mcp_url: str, api_key: str) -> Optional[str]:
    """Convert relative date keywords ('yesterday', 'today', 'গতকাল', 'কালকের', 'পরশু') to YYYY-MM-DD."""
    s = unicodedata.normalize("NFC", str(raw_val or "").strip()).lower()
    if not s or re.match(r"^\d{4}-\d{2}-\d{2}", s):
        return None
    s_ascii = s.translate(BN_TO_EN_DIGITS)
    m_dmy = re.match(r"^(\d{1,2})[./-](\d{1,2})[./-](20\d{2})$", s_ascii)
    if m_dmy:
        dd, mm, yyyy = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        try:
            return datetime.date(yyyy, mm, dd).isoformat()
        except ValueError:
            return None
    offset: Optional[int] = None
    if re.search(r"^(?:today|আজ|আজকে|আজকের|aj|ajke)$", s):
        offset = 0
    elif re.search(r"^(?:yesterday|গতকাল|গতকালের|গত\s*কাল|গত\s*দিন|গত\s*দিনের|গতদিন|গতদিনের|আগের\s*দিন|আগের\s*দিনের|কালকের|কালকে|gotokal|gotokaler|kalker|kalke|goto\s*din)$", s):
        offset = -1
    elif re.search(r"^(?:day[_\s-]*before[_\s-]*yesterday|পরশু|পরশুদিন|2\s*days?\s*ago)$", s):
        offset = -2
    else:
        m_days = re.match(r"^(\d+)\s*days?\s*ago$", s.translate(BN_TO_EN_DIGITS))
        if m_days:
            offset = -int(m_days.group(1))
    if offset is None:
        return None
    today_s = _get_business_today_date(mcp_url, api_key)
    try:
        dt = datetime.date.fromisoformat(today_s) + datetime.timedelta(days=offset)
        return dt.isoformat()
    except ValueError:
        return None


def _normalize_date_fields(
    norm: Dict[str, Any], mcp_url: str, api_key: str, notes: List[str], source_text: str = ""
) -> None:
    """Resolve any relative date keywords in date fields into YYYY-MM-DD."""
    asks_yest = _asks_about_yesterday_only(source_text) if source_text else False
    for field in (
        "target_date",
        "date",
        "sale_date",
        "collection_date",
        "expense_date",
        "cash_out_date",
        "start_date",
        "end_date",
    ):
        if field in norm and norm[field] is not None:
            raw_v = str(norm[field]).strip()
            if asks_yest and raw_v.lower() in ("today", "আজ", "আজকে", "আজকের", "aj", "ajke"):
                raw_v = "yesterday"
            resolved = _resolve_relative_date_str(raw_v, mcp_url, api_key)
            if resolved:
                if field == "start_date":
                    norm[field] = f"{resolved}T00:00:00"
                elif field == "end_date":
                    norm[field] = f"{resolved}T23:59:59"
                else:
                    norm[field] = resolved
                notes.append(f"{raw_v} -> {resolved}")


def normalize_args_with_live_db(
    tool_name: str,
    args: Dict[str, Any],
    mcp_url: str,
    api_key: str,
    source_text: str = "",
) -> Tuple[Dict[str, Any], List[str]]:
    """Normalize pagination, defaults, dates, codes, and live aliases safely."""
    norm = copy.deepcopy(args if isinstance(args, dict) else {})
    notes: List[str] = []

    if "limit" in norm and "size" not in norm:
        try:
            norm["size"] = max(1, min(int(norm.pop("limit")), 100))
        except Exception:
            norm.pop("limit", None)

    # Resolve relative date keywords (e.g. target_date="yesterday" -> "2026-11-26") on all tools
    _normalize_date_fields(norm, mcp_url, api_key, notes, source_text=source_text)

    # Preserve exact user script & names on entity creation tools!
    if tool_name in (
        "create_customer",
        "create_product",
        "create_supplier",
        "create_farm",
        "create_expense_category",
    ):
        return norm, notes

    catalog = get_live_catalog(mcp_url, api_key)
    customers = catalog.get("customers", [])
    suppliers = catalog.get("suppliers", [])
    products = catalog.get("products", [])
    expense_categories = catalog.get("expense_categories", [])

    # Enforce explicit CUST-xxxxx / SUP-xxxxx disambiguation codes from user/sub-task prompt
    src_ascii = unicodedata.normalize("NFC", str(source_text or "")).translate(BN_TO_EN_DIGITS)
    explicit_codes = sorted({m.upper() for m in re.findall(r"\bCUST-\d+\b", src_ascii, re.I)})
    explicit_sup_codes = sorted({m.upper() for m in re.findall(r"\bSUP-\d+\b", src_ascii, re.I)})

    def _apply_explicit_sup_code_if_safe(sup_val: Any) -> Any:
        if len(explicit_sup_codes) == 1:
            tcode = explicit_sup_codes[0]
            sval = str(sup_val or "").strip()
            if sval.upper() == tcode:
                return tcode
            for s in suppliers:
                if str(s.get("supplier_code") or "").upper() == tcode:
                    sname = unicodedata.normalize("NFC", str(s.get("name") or "").strip())
                    if not sval or _norm_bn_orth(sval) == _norm_bn_orth(sname) or _norm_bn_orth(sval) in _norm_bn_orth(sname):
                        if sval != tcode:
                            notes.append(f"{sval} -> {tcode}")
                        return tcode
        return sup_val

    def _apply_explicit_code_if_safe(cust_val: Any) -> Any:
        if len(explicit_codes) == 1:
            tcode = explicit_codes[0]
            sval = str(cust_val or "").strip()
            if sval.upper() == tcode:
                return tcode
            for c in customers:
                if str(c.get("customer_code") or "").upper() == tcode:
                    cname = unicodedata.normalize("NFC", str(c.get("name") or "").strip())
                    if not sval or _norm_bn_orth(sval) == _norm_bn_orth(cname) or _norm_bn_orth(sval) in _norm_bn_orth(cname):
                        if sval != tcode:
                            notes.append(f"{sval} -> {tcode}")
                        return tcode
        return cust_val

    if tool_name in ("reconcile_daily_cash", "commit_daily_batch"):
        for s in norm.get("sales") or []:
            if isinstance(s, dict):
                if s.get("customer"):
                    s["customer"] = resolve_customer_alias(s["customer"], customers, notes)
                for it in s.get("items") or []:
                    if isinstance(it, dict):
                        if it.get("product"):
                            it["product"] = resolve_product_alias(it["product"], products, notes)
                        _normalize_item_pricing(it)
        for p_ord in norm.get("purchases") or []:
            if isinstance(p_ord, dict):
                if p_ord.get("supplier"):
                    p_ord["supplier"] = resolve_supplier_alias(p_ord["supplier"], suppliers, notes)
                for it in p_ord.get("items") or []:
                    if isinstance(it, dict):
                        if it.get("product"):
                            it["product"] = resolve_product_alias(it["product"], products, notes)
                        _normalize_item_pricing(it)
        for c in norm.get("collections") or []:
            if isinstance(c, dict):
                if c.get("customer"):
                    c["customer"] = resolve_customer_alias(c["customer"], customers, notes)
                c["payment_method"] = _normalize_cash_payment_method(c.get("payment_method"))
        if tool_name == "commit_daily_batch":
            existing_idem = str(norm.get("idempotency_key") or "").strip()
            if len(existing_idem) < 4 or existing_idem.startswith("daily-2026-11-"):
                norm["idempotency_key"] = f"agent-{int(time.time())}-{secrets.token_hex(3)}"

    elif tool_name == "add_cash_sale_remainder":
        if norm.get("customer"):
            norm["customer"] = _apply_explicit_code_if_safe(norm["customer"])
            norm["customer"] = resolve_customer_alias(norm["customer"], customers, notes)
        if norm.get("remainder_product"):
            norm["remainder_product"] = resolve_product_alias(
                norm["remainder_product"], products, notes
            )
        for it in norm.get("known_items") or []:
            if isinstance(it, dict) and it.get("product"):
                it["product"] = resolve_product_alias(it["product"], products, notes)

    elif tool_name == "reconcile_customer_daily_sales":
        if norm.get("customer"):
            norm["customer"] = _apply_explicit_code_if_safe(norm["customer"])
            norm["customer"] = resolve_customer_alias(norm["customer"], customers, notes)
        if norm.get("remainder_product"):
            norm["remainder_product"] = resolve_product_alias(
                norm["remainder_product"], products, notes
            )
        for it in norm.get("specified_items") or []:
            if isinstance(it, dict):
                if it.get("product"):
                    it["product"] = resolve_product_alias(it["product"], products, notes)
                if it.get("total_price") is None and it.get("unit_price") is not None and it.get("quantity") is not None:
                    try:
                        q_val = float(it["quantity"])
                        u_val = float(it["unit_price"])
                        if q_val > 0 and u_val > 0:
                            it["total_price"] = round(q_val * u_val, 2)
                    except (TypeError, ValueError):
                        pass

    elif tool_name in ("create_sale", "create_sale_return"):
        if norm.get("customer"):
            norm["customer"] = _apply_explicit_code_if_safe(norm["customer"])
            norm["customer"] = resolve_customer_alias(norm["customer"], customers, notes)
        for it in norm.get("items") or []:
            if isinstance(it, dict):
                if it.get("product"):
                    it["product"] = resolve_product_alias(it["product"], products, notes)
                _normalize_item_pricing(it)
        explicit_cash_sale = bool(
            re.search(
                r"(?:নগদে|নগদ\s+বিক্রি|ক্যাশে|পেইড|ফুল\s*পেইড|পুরো\s*টাকা|\bin\s+cash\b|\bcash\s+sale\b|\bfull\s*paid\b|\bnogode\b|\bnagode\b)",
                src_ascii,
                re.I,
            )
        )
        if tool_name == "create_sale" and (
            str(norm.get("customer") or "").strip() in ("নগদ বিক্রি", "নগদ বিক্রয়")
            or explicit_cash_sale
        ):
            if not re.search(r"(?:বাকিতে|(?:^|[\s,।(\-])বাকি(?=$|[\s,।)\-])|\bdue\b|\bbaki\b|আংশিক|জমা\s*\d)", src_ascii, re.I):
                try:
                    paid_cur = float(norm.get("paid_amount") or 0.0)
                except (TypeError, ValueError):
                    paid_cur = 0.0
                if paid_cur <= 0.0:
                    est_total = 0.0
                    can_sum = True
                    for it in norm.get("items") or []:
                        if not isinstance(it, dict):
                            continue
                        if it.get("pricing_mode") == "total_price" and it.get("total_price") is not None:
                            est_total += float(it["total_price"])
                        elif it.get("unit_price") is not None and it.get("quantity") is not None and float(it.get("unit_price") or 0.0) > 0:
                            est_total += float(it["quantity"]) * float(it["unit_price"])
                        else:
                            can_sum = False
                    if can_sum and est_total > 0:
                        norm["paid_amount"] = round(est_total, 2)

    elif tool_name in ("create_purchase", "create_product_return"):
        if norm.get("supplier"):
            norm["supplier"] = _apply_explicit_sup_code_if_safe(norm["supplier"])
            norm["supplier"] = resolve_supplier_alias(norm["supplier"], suppliers, notes)
        for it in norm.get("items") or []:
            if isinstance(it, dict):
                if it.get("product"):
                    it["product"] = resolve_product_alias(it["product"], products, notes)
                _normalize_item_pricing(it)

    elif tool_name in ("create_collection", "get_customer_ledger", "get_customer_snapshot", "update_customer"):
        if norm.get("customer"):
            norm["customer"] = _apply_explicit_code_if_safe(norm["customer"])
            norm["customer"] = resolve_customer_alias(norm["customer"], customers, notes)
        if tool_name == "create_collection":
            norm["payment_method"] = _normalize_cash_payment_method(norm.get("payment_method"))

    elif tool_name in ("create_supplier_payment", "get_supplier_ledger"):
        if norm.get("supplier"):
            norm["supplier"] = _apply_explicit_sup_code_if_safe(norm["supplier"])
            norm["supplier"] = resolve_supplier_alias(norm["supplier"], suppliers, notes)
        if tool_name == "create_supplier_payment":
            norm["payment_method"] = _normalize_cash_payment_method(norm.get("payment_method"))

    elif tool_name == "create_expense" and norm.get("category"):
        raw_cat = str(norm["category"]).strip()
        active_cats = [
            ec for ec in expense_categories
            if isinstance(ec, dict) and ec.get("name") and str(ec.get("status") or "active").lower() == "active"
        ]
        cat_map = {_norm_bn_orth(ec["name"]): str(ec["name"]).strip() for ec in active_cats}
        cat_key = _norm_bn_orth(raw_cat)
        if cat_key in cat_map:
            if cat_map[cat_key] != raw_cat:
                notes.append(f"{raw_cat} -> {cat_map[cat_key]}")
            norm["category"] = cat_map[cat_key]
        elif cat_map and source_text:
            src_norm = _norm_bn_orth(source_text)
            for ec in sorted(active_cats, key=lambda x: len(str(x.get("name") or "")), reverse=True):
                ec_name = str(ec["name"]).strip()
                ec_norm = _norm_bn_orth(ec_name)
                if ec_norm in ("owner",) and ec_norm not in src_norm:
                    continue
                if len(ec_norm) >= 2 and ec_norm in src_norm:
                    notes.append(f"{raw_cat} -> {ec_name}")
                    norm["category"] = ec_name
                    break

    elif tool_name == "create_cash_out":
        if norm.get("customer"):
            norm["customer"] = _apply_explicit_code_if_safe(norm["customer"])
            norm["customer"] = resolve_customer_alias(norm["customer"], customers, notes)
        norm.pop("customer_code", None)
        norm.pop("payment_method", None)
        raw_cust_arg = str(norm.get("customer") or "").strip()
        raw_reason = str(norm.get("reason") or "").strip()
        is_generic_reason = raw_reason.lower() in (
            "", "cash_out", "cash out", "cashout", "ক্যাশ আউট", "ক্যাশআউট", "টাকা জমা", "জমা", "—", "-"
        )
        if is_generic_reason:
            resolved_cust = raw_cust_arg
            if not resolved_cust and source_text:
                src_orth = _norm_bn_orth(source_text)
                for c in sorted(customers, key=lambda x: len(str(x.get("name") or "")), reverse=True):
                    if not isinstance(c, dict):
                        continue
                    cn = unicodedata.normalize("NFC", str(c.get("name") or "").strip())
                    co = _norm_bn_orth(cn)
                    cc = str(c.get("customer_code") or "").strip()
                    if (len(co) >= 2 and co in src_orth) or (cc and cc.lower() in src_ascii.lower()):
                        resolved_cust = cn
                        break
            if resolved_cust:
                norm["reason"] = f"{resolved_cust}-এর টাকা জমা"
                notes.append(f"cash_out.reason -> {norm['reason']}")
            elif not raw_reason:
                norm["reason"] = "ক্যাশ আউট"

    elif tool_name in ("list_expenses", "list_collections", "list_sales", "list_cash_outs", "list_supplier_payments"):
        if not norm.get("start_date") and not norm.get("end_date"):
            if _asks_about_yesterday_only(source_text):
                today = _get_business_today_date(mcp_url, api_key)
                yest = (datetime.date.fromisoformat(today) - datetime.timedelta(days=1)).isoformat()
                norm["start_date"] = f"{yest}T00:00:00"
                norm["end_date"] = f"{yest}T23:59:59"
                if not norm.get("size") or int(norm.get("size") or 0) < 50:
                    norm["size"] = 50
            elif _asks_about_today_only(source_text):
                today = _get_business_today_date(mcp_url, api_key)
                norm["start_date"] = f"{today}T00:00:00"
                norm["end_date"] = f"{today}T23:59:59"
        if tool_name == "list_sales" and norm.get("search"):
            raw_search = str(norm.get("search") or "").strip()
            search_norm = _norm_bn_orth(raw_search)
            known_cust_keys = {
                _norm_bn_orth(str(c.get("name") or ""))
                for c in customers
                if isinstance(c, dict) and c.get("name")
            }
            known_prod_keys = {
                _norm_bn_orth(str(p.get("name") or ""))
                for p in products
                if isinstance(p, dict) and p.get("name")
            }
            looks_like_product_filter = (
                "," in raw_search
                or bool(re.search(r"(?:ডিম|egg|লাল\s*ডিম|সাদা\s*ডিম|কো[য়েয়]ল|কো[য়েয়]ক|হাঁস|koyel|koyek|lal\s*dim|sada\s*dim)", raw_search, re.I))
                or (search_norm in known_prod_keys)
            )
            if looks_like_product_filter and search_norm not in known_cust_keys:
                norm.pop("search", None)
                if not norm.get("size") or int(norm.get("size") or 0) < 50:
                    norm["size"] = 50
                notes.append(f"list_sales.search '{raw_search}' removed (product filter unsupported -> full date range)")

    elif tool_name == "get_daily_stock_report":
        if norm.get("product"):
            norm["product"] = resolve_product_alias(norm["product"], products, notes)

    elif tool_name == "search_customers" and norm.get("search"):
        resolved_q = resolve_customer_alias(norm["search"], customers, notes)
        if resolved_q != norm["search"]:
            norm["search"] = resolved_q

    elif tool_name == "search_suppliers" and norm.get("search"):
        resolved_s = resolve_supplier_alias(norm["search"], suppliers, notes)
        if resolved_s != norm["search"]:
            norm["search"] = resolved_s

    elif tool_name == "search_products" and norm.get("search"):
        resolved_p = resolve_product_alias(norm["search"], products, notes)
        if resolved_p != norm["search"]:
            norm["search"] = resolved_p

    unique_notes = list(dict.fromkeys(notes))
    return norm, unique_notes


_CO_GENERIC_TOKENS = {
    _norm_bn_orth(w)
    for w in (
        "মিয়া", "মিয়া", "ইসলাম", "উদ্দিন", "উদ্দীন", "আহমেদ", "আহমদ", "হক",
        "শেখ", "খান", "হোসেন", "আলী", "আলি", "রহমান", "করিম", "ভাই", "সাহেব",
        "স্টোর", "ট্রেডার্স", "এন্টারপ্রাইজ", "পোল্ট্রি", "ফার্ম",
        "নগদ", "বিক্রি", "হিসাব", "ক্যাশ", "টাকা", "জমা", "খরচ", "আউট", "কালেকশন",
    )
}


def reconcile_collection_cash_out_status(data: Dict[str, Any]) -> Dict[str, Any]:
    """Reconcile unmatched `other_cash_outs` against multi-word customer names via Bengali stems."""
    if not isinstance(data, dict):
        return data
    others = data.get("other_cash_outs") or []
    not_out = data.get("not_cashed_out") or []
    part_out = data.get("partially_cashed_out") or []
    if not others or not (not_out or part_out):
        return data

    out = copy.deepcopy(data)
    all_rows: List[Dict[str, Any]] = []
    for key in ("cashed_out", "partially_cashed_out", "not_cashed_out"):
        for row in out.get(key) or []:
            if isinstance(row, dict):
                all_rows.append(row)

    # Precompute normalized full/distinguishing Bengali & Latin tokens per collected customer
    cand_meta: List[Tuple[Dict[str, Any], str, List[str], List[str]]] = []
    for row in all_rows:
        cname = unicodedata.normalize("NFC", str(row.get("customer_name") or "").strip())
        if not cname:
            continue
        words = [
            _norm_bn_orth(w)
            for w in re.findall(r"[\u0980-\u09FFA-Za-z0-9]+", cname)
            if len(w.strip()) >= 2
        ]
        dist_bn = [w for w in words if w not in _CO_GENERIC_TOKENS]
        if not dist_bn and words and len(words[0]) >= 3:
            dist_bn = [words[0]]
        dist_lat = []
        for w in dist_bn:
            lat = _strip_noise_latin(transliterate_bn_to_latin(w) if BN_CHAR_RE.search(w) else w)
            if len(lat) >= 4:
                dist_lat.append(lat)
        cand_meta.append((row, _norm_bn_orth(cname), dist_bn, dist_lat))

    remaining_others: List[Dict[str, Any]] = []
    changed = False

    for co in out.get("other_cash_outs") or []:
        if not isinstance(co, dict):
            continue
        src_type = str(co.get("source_type") or "").strip().lower()
        co_amt = float(co.get("amount") or 0.0)
        hay_raw = f"{co.get('reason') or ''} {co.get('notes') or ''}".strip()
        hay_norm = _norm_bn_orth(hay_raw)
        if src_type == "cash_sale" or co_amt <= 0 or not hay_norm or _norm_bn_orth("নগদ বিক্রি") in hay_norm:
            remaining_others.append(co)
            continue

        hay_stems: set[str] = set()
        hay_lat_stems: set[str] = set()
        for hw in re.findall(r"[\u0980-\u09FFA-Za-z0-9]+", unicodedata.normalize("NFC", hay_raw)):
            for stem in _strip_bn_inflection(hw):
                sn = _norm_bn_orth(stem)
                if len(sn) >= 2:
                    hay_stems.add(sn)
            lat_hw = _strip_noise_latin(transliterate_bn_to_latin(hw) if BN_CHAR_RE.search(hw) else hw)
            for lstem in (lat_hw, re.sub(r"(?:er|r)$", "", lat_hw)):
                if len(lstem) >= 4:
                    hay_lat_stems.add(lstem)

        scored: List[Tuple[int, Dict[str, Any]]] = []
        for row, full_bn, dist_bn, dist_lat in cand_meta:
            score = 0
            if full_bn and (full_bn in hay_norm or (dist_bn and all(t in hay_stems for t in dist_bn))):
                score = 2
            elif any((t in hay_stems) for t in dist_bn if len(t) >= 3 or len(dist_bn) == 1):
                score = 1
            elif any(lt in hay_lat_stems for lt in dist_lat):
                score = 1
            if score > 0:
                scored.append((score, row))

        matched_row: Optional[Dict[str, Any]] = None
        if scored:
            max_sc = max(sc for sc, _ in scored)
            all_top = [r for sc, r in scored if sc == max_sc]
            pending_top = [r for r in all_top if float(r.get("pending_amount") or 0.0) > 0.01]
            if len(all_top) == 1 and len(pending_top) == 1:
                matched_row = pending_top[0]
            elif pending_top:
                exact_amt = [r for r in pending_top if abs(float(r.get("pending_amount") or 0.0) - co_amt) <= 1.0]
                if len(exact_amt) == 1:
                    matched_row = exact_amt[0]

        if matched_row is None:
            remaining_others.append(co)
            continue

        changed = True
        col_amt = float(matched_row.get("collected_amount") or 0.0)
        new_co_amt = round(float(matched_row.get("cashed_out_amount") or 0.0) + co_amt, 2)
        matched_row["cashed_out_amount"] = new_co_amt
        matched_row["pending_amount"] = round(max(0.0, col_amt - new_co_amt), 2)
        matched_row.setdefault("cash_outs", []).append({
            "cash_out_no": co.get("cash_out_no"),
            "amount": round(co_amt, 2),
            "reason": co.get("reason"),
            "match_method": "reason_token_reconciled",
        })

    if not changed:
        return data

    cashed_out: List[Dict[str, Any]] = []
    partially: List[Dict[str, Any]] = []
    not_cashed: List[Dict[str, Any]] = []
    total_col = 0.0
    total_co_col = 0.0
    total_pend = 0.0

    for row in all_rows:
        col_v = round(float(row.get("collected_amount") or 0.0), 2)
        co_v = round(float(row.get("cashed_out_amount") or 0.0), 2)
        pend_v = round(max(0.0, col_v - co_v), 2)
        row["cashed_out_amount"] = co_v
        row["pending_amount"] = pend_v
        total_col += col_v
        total_co_col += co_v
        total_pend += pend_v
        if co_v <= 0.0:
            not_cashed.append(row)
        elif pend_v <= 0.01:
            cashed_out.append(row)
        else:
            partially.append(row)

    sm = out.setdefault("summary", {})
    sm["customers_collected_count"] = len(all_rows)
    sm["cashed_out_count"] = len(cashed_out)
    sm["partially_cashed_out_count"] = len(partially)
    sm["not_cashed_out_count"] = len(not_cashed)
    sm["total_collected"] = round(total_col, 2)
    sm["total_cashed_out_from_collections"] = round(total_co_col, 2)
    sm["total_pending_cash_out"] = round(total_pend, 2)

    out["cashed_out"] = cashed_out
    out["partially_cashed_out"] = partially
    out["not_cashed_out"] = not_cashed
    out["other_cash_outs"] = remaining_others
    return out
