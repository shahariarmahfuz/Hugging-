"""MCP JSON-RPC client, connection resolution, live catalog caching, and system prompt builder."""

import concurrent.futures
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    DB_CACHE_TTL_SEC,
    DEFAULT_TARGET_APP_URL_ENV,
    DEFAULT_TARGET_APP_URL_FILE,
    HISAB_SYSTEM_PROMPT,
    LOCAL_BACKEND_MCP_URL,
    NEXT_EGG_MCP_KEY_FILE,
    TEST_FIXTURE_NAME_RE,
)

CACHE_LOCK = threading.Lock()


_DB_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


def get_default_target_app_url() -> str:
    """Return configured default Target Next Egg Web App URL if present."""
    if DEFAULT_TARGET_APP_URL_ENV:
        return DEFAULT_TARGET_APP_URL_ENV
    if DEFAULT_TARGET_APP_URL_FILE and os.path.isfile(DEFAULT_TARGET_APP_URL_FILE):
        try:
            with open(DEFAULT_TARGET_APP_URL_FILE, "r", encoding="utf-8") as f:
                val = f.read().strip().rstrip("/")
                if val:
                    return val
        except OSError:
            pass
    return ""


def _load_mcp_key() -> str:
    """Read local Colab default scoped MCP API key from disk without exposing it."""
    if not NEXT_EGG_MCP_KEY_FILE or not os.path.isfile(NEXT_EGG_MCP_KEY_FILE):
        return ""
    try:
        with open(NEXT_EGG_MCP_KEY_FILE, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


_PLACEHOLDER_KEY_RE = re.compile(
    r"^(?:<[^>]+>|your[_\-\s]*mcp[_\-\s]*key|your[_\-\s]*api[_\-\s]*key|egg_mcp_\.\.\.|\.\.\.|changeme|replace[_\-\s]*me)$",
    re.IGNORECASE,
)


def is_placeholder_mcp_key(val: Optional[str]) -> bool:
    """Return True when the supplied API key is an unreplaced documentation placeholder."""
    clean = (val or "").strip()
    if not clean:
        return False
    return bool(_PLACEHOLDER_KEY_RE.match(clean) or (clean.startswith("<") and clean.endswith(">")))


def _strip_code_fence(text: str) -> str:
    """Strip surrounding triple-backtick markdown fences if pasted from docs."""
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return s


def _parse_compact_slm_snippet(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract (MCP_URL, Bearer/x-api-key token) from Next Egg Compact SLM client snippet."""
    url_m = re.search(
        r"""(?:MCP_URL|SERVER_URL|URL)\s*[:=]\s*["'](https?://[^"'\s]+)["']""",
        text,
        re.IGNORECASE,
    )
    auth_m = re.search(
        r"""["']?Authorization["']?\s*[:=]\s*["']\s*Bearer\s+([^"'\s}]+)["']""",
        text,
        re.IGNORECASE,
    )
    xkey_m = re.search(
        r"""["']?x-api-key["']?\s*[:=]\s*["']([^"'\s}]+)["']""",
        text,
        re.IGNORECASE,
    )
    url = url_m.group(1).strip() if url_m else None
    key = (auth_m.group(1).strip() if auth_m else None) or (xkey_m.group(1).strip() if xkey_m else None)
    if key and is_placeholder_mcp_key(key):
        raise ValueError("কনফিগে ডামি/প্লেসহোল্ডার API Key (<YOUR_MCP_KEY>) রয়েছে — Next Egg অ্যাপ থেকে আসল egg_mcp_... কী দিন।")
    return url, key


def parse_mcp_servers_json(raw_json: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Extract (serverUrl, api_key) from mcpServers JSON or Next Egg Compact SLM snippet."""
    if not raw_json or not raw_json.strip():
        return None, None
    cleaned = _strip_code_fence(raw_json)
    if not cleaned:
        return None, None

    if not cleaned.startswith("{"):
        slm_url, slm_key = _parse_compact_slm_snippet(cleaned)
        if slm_url or slm_key:
            return slm_url, slm_key

    try:
        obj = json.loads(cleaned)
    except Exception as exc:
        slm_url, slm_key = _parse_compact_slm_snippet(cleaned)
        if slm_url or slm_key:
            return slm_url, slm_key
        raise ValueError(f"MCP JSON সঠিক ফরম্যাটে নেই: {exc}") from exc

    if not isinstance(obj, dict):
        raise ValueError("MCP কনফিগ অবশ্যই JSON অবজেক্ট হতে হবে।")

    entry = None
    if isinstance(obj.get("mcpServers"), dict) and obj["mcpServers"]:
        # Prefer 'next_egg' entry if present, otherwise first entry
        servers = obj["mcpServers"]
        entry = servers.get("next_egg") or next(iter(servers.values()))
    elif "serverUrl" in obj or "url" in obj:
        entry = obj

    if not isinstance(entry, dict):
        raise ValueError("JSON-এর ভেতর 'mcpServers' বা 'serverUrl' পাওয়া যায়নি।")

    url = str(entry.get("serverUrl") or entry.get("url") or "").strip() or None
    headers = entry.get("headers") if isinstance(entry.get("headers"), dict) else {}
    api_key = None
    for hk, hv in headers.items():
        hk_low = str(hk).strip().lower()
        val = str(hv or "").strip()
        if hk_low == "authorization":
            if val.lower().startswith("bearer "):
                val = val[7:].strip()
            if val:
                if is_placeholder_mcp_key(val):
                    raise ValueError("JSON-এর ভেতর ডামি/প্লেসহোল্ডার API Key (<YOUR_MCP_KEY>) রয়েছে — আসল egg_mcp_... কী দিন।")
                api_key = val
                break
        elif hk_low == "x-api-key" and val:
            if is_placeholder_mcp_key(val):
                raise ValueError("JSON-এর ভেতর ডামি/প্লেসহোল্ডার API Key (<YOUR_MCP_KEY>) রয়েছে — আসল egg_mcp_... কী দিন।")
            api_key = val
            break
    return url, api_key


def normalize_mcp_endpoint(raw_url: str) -> Tuple[str, str]:
    """Normalize any base app URL or MCP URL into (mcp_url, app_base_url)."""
    clean = (raw_url or "").strip().rstrip("/")
    if not clean:
        raise ValueError("Target Next Egg সার্ভিস URL খালি রাখা যাবে না।")
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("সঠিক http:// বা https:// URL দিন।")

    path_low = parsed.path.rstrip("/").lower()
    if path_low.endswith("/api/v1/mcp"):
        base_mcp = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
        app_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')[:-len('/api/v1/mcp')]}"
    elif path_low.endswith("/api/v1"):
        base_mcp = clean + "/mcp"
        app_url = clean[: -len("/api/v1")]
    elif path_low.endswith("/mcp"):
        base_mcp = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
        app_url = f"{parsed.scheme}://{parsed.netloc}"
    else:
        base_mcp = clean + "/api/v1/mcp"
        app_url = clean

    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    if "profile" not in qs:
        sep = "&" if "?" in base_mcp and parsed.query else "?"
        mcp_url = f"{base_mcp}{f'?{parsed.query}&' if parsed.query else '?'}profile=slm"
    else:
        mcp_url = f"{base_mcp}?{parsed.query}" if parsed.query else base_mcp
    return mcp_url, app_url


def resolve_target_connection(
    target_url: Optional[str],
    mcp_api_key: Optional[str],
    mcp_config_json: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Resolve (mcp_url, api_key, app_url), prioritizing explicit URL/key fields over optional snippet."""
    clean_url = (target_url or "").strip()
    clean_key = (mcp_api_key or "").strip()
    if clean_key and is_placeholder_mcp_key(clean_key):
        raise ValueError(
            "ডামি/প্লেসহোল্ডার API Key (<YOUR_MCP_KEY>) দেওয়া হয়েছে — Next Egg অ্যাপ থেকে আসল egg_mcp_... কী দিন।"
        )

    cfg_url: Optional[str] = None
    cfg_key: Optional[str] = None
    cfg_error: Optional[ValueError] = None
    if mcp_config_json and mcp_config_json.strip():
        try:
            cfg_url, cfg_key = parse_mcp_servers_json(mcp_config_json)
        except ValueError as exc:
            cfg_error = exc

    default_app = get_default_target_app_url()
    raw_target = clean_url or (cfg_url or "").strip() or default_app or LOCAL_BACKEND_MCP_URL
    if not clean_url and not cfg_url and cfg_error is not None:
        raise cfg_error
    mcp_url, app_url = normalize_mcp_endpoint(raw_target)

    supplied_key = clean_key or (cfg_key or "").strip()
    if supplied_key:
        return mcp_url, supplied_key, app_url

    if cfg_error is not None:
        # Surface JSON/placeholder hint only when explicit API key is missing and target isn't trusted default
        target_netloc_check = urllib.parse.urlparse(mcp_url).netloc.lower()
        default_netloc = urllib.parse.urlparse(default_app).netloc.lower() if default_app else ""
        if target_netloc_check not in {"127.0.0.1:8000", "127.0.0.1:3000", "localhost:8000", "localhost:3000", default_netloc}:
            raise cfg_error

    target_netloc = urllib.parse.urlparse(mcp_url).netloc.lower()
    trusted_netlocs = {
        "127.0.0.1:8000",
        "127.0.0.1:3000",
        "localhost:8000",
        "localhost:3000",
    }
    if default_app:
        trusted_netlocs.add(urllib.parse.urlparse(default_app).netloc.lower())

    if target_netloc in trusted_netlocs:
        local_key = _load_mcp_key()
        if local_key:
            # Inside the Space container, talk to FastAPI backend via localhost loopback to avoid TLS roundtrips
            if default_app and target_netloc == urllib.parse.urlparse(default_app).netloc.lower():
                local_mcp, _ = normalize_mcp_endpoint(LOCAL_BACKEND_MCP_URL)
                return local_mcp, local_key, app_url
            return mcp_url, local_key, app_url
        raise ValueError("সার্ভারে ডিফল্ট MCP কী পাওয়া যায়নি; সেটিংস থেকে MCP API Key দিন।")

    raise ValueError(
        "অন্য সার্ভারের জন্য সেটিংস থেকে পুরো mcpServers JSON অথবা সেই সার্ভারের MCP API Key দিন।"
    )


def _key_fingerprint(api_key: str) -> str:
    """Short non-reversible hash for cache keys."""
    return hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:12]


def call_mcp_raw(
    method: str,
    params: Optional[Dict[str, Any]],
    mcp_url: str,
    api_key: str,
) -> Dict[str, Any]:
    """Send raw JSON-RPC 2.0 request to target Next Egg MCP endpoint."""
    payload = {
        "jsonrpc": "2.0",
        "id": int(time.time() * 1000),
        "method": method,
        "params": params if params is not None else {},
    }
    req = urllib.request.Request(
        mcp_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "NextEgg-AI-Agent/2.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        try:
            err_json = json.loads(err_text)
            msg = err_json.get("error", {}).get("message") or err_text
        except Exception:
            err_json = {"raw": err_text}
            msg = f"HTTP {exc.code}: {err_text[:250]}"
        return {"ok": False, "is_error": True, "data": err_json, "error": msg}
    except Exception as exc:
        return {
            "ok": False,
            "is_error": True,
            "data": {"error": "mcp_connection_error", "message": str(exc)},
            "error": str(exc),
        }

    try:
        rpc = json.loads(raw_body)
    except Exception:
        return {
            "ok": False,
            "is_error": True,
            "data": {"raw": raw_body[:500]},
            "error": "টার্গেট সার্ভার থেকে সঠিক JSON-RPC রেসপন্স আসেনি।",
        }

    if "error" in rpc and rpc["error"]:
        err_obj = rpc["error"]
        msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
        return {"ok": False, "is_error": True, "data": err_obj, "error": msg}

    return {
        "ok": True,
        "is_error": False,
        "data": rpc.get("result") or {},
        "error": None,
    }


def call_mcp(
    tool_name: str,
    arguments: Optional[Dict[str, Any]],
    mcp_url: str,
    api_key: str,
) -> Dict[str, Any]:
    """Execute one JSON-RPC 2.0 tools/call against target Next Egg MCP endpoint."""
    raw = call_mcp_raw(
        "tools/call",
        {"name": tool_name, "arguments": arguments or {}},
        mcp_url,
        api_key,
    )
    if not raw.get("ok"):
        return raw

    result = raw.get("data") or {}
    is_err = bool(result.get("isError"))
    content = result.get("content") or []
    parsed_data: Any = result
    if isinstance(content, list) and content:
        first_text = content[0].get("text") if isinstance(content[0], dict) else None
        if isinstance(first_text, str):
            try:
                parsed_data = json.loads(first_text)
            except Exception:
                parsed_data = {"raw_text": first_text}

    err_msg = None
    if is_err:
        if isinstance(parsed_data, dict):
            err_msg = (
                parsed_data.get("message")
                or parsed_data.get("error")
                or json.dumps(parsed_data, ensure_ascii=False)
            )
        else:
            err_msg = str(parsed_data)

    return {
        "ok": not is_err,
        "is_error": is_err,
        "data": parsed_data,
        "error": err_msg,
    }


def invalidate_db_cache(mcp_url: str, api_key: str) -> None:
    """Clear the cached catalog for a target host/key after write operations."""
    cache_key = (mcp_url, _key_fingerprint(api_key))
    with CACHE_LOCK:
        _DB_CACHE.pop(cache_key, None)


def _fetch_all_items(
    tool_name: str,
    mcp_url: str,
    api_key: str,
    page_size: int = 100,
    max_pages: int = 25,
) -> List[Dict[str, Any]]:
    """Fetch paginated items from search_customers/search_suppliers/search_products concurrently."""
    first = call_mcp(tool_name, {"page": 1, "size": page_size}, mcp_url, api_key)
    if not first.get("ok") or not isinstance(first.get("data"), dict):
        return []
    first_items = first["data"].get("items") or []
    total = int(first["data"].get("total") or len(first_items))
    actual_size = int(first["data"].get("size") or len(first_items) or page_size)
    if not first_items or len(first_items) >= total or actual_size <= 0:
        return first_items

    total_pages = min(max_pages, (total + actual_size - 1) // actual_size)
    collected = list(first_items)
    if total_pages > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [
                pool.submit(
                    call_mcp, tool_name, {"page": p, "size": actual_size}, mcp_url, api_key
                )
                for p in range(2, total_pages + 1)
            ]
            for fut in futs:
                res = fut.result()
                if res.get("ok") and isinstance(res.get("data"), dict):
                    collected.extend(res["data"].get("items") or [])
    return collected


def _prioritize_real_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort human-named business records ahead of automated test fixtures."""
    return sorted(
        items,
        key=lambda x: (
            1 if TEST_FIXTURE_NAME_RE.search(str(x.get("name") or "")) else 0,
            str(x.get("name") or "").lower(),
        ),
    )


def _fetch_catalog_live(mcp_url: str, api_key: str) -> Dict[str, Any]:
    """Fetch fresh products, customers, suppliers, and expense categories concurrently."""
    def _fetch_cats() -> List[Dict[str, Any]]:
        try:
            res = call_mcp("list_expense_categories", {}, mcp_url, api_key)
            if res.get("ok") and isinstance(res.get("data"), dict):
                return list(res["data"].get("items") or [])
        except Exception:
            pass
        return []

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        f_prod = pool.submit(_fetch_all_items, "search_products", mcp_url, api_key, 100, 25)
        f_cust = pool.submit(_fetch_all_items, "search_customers", mcp_url, api_key, 100, 25)
        f_supp = pool.submit(_fetch_all_items, "search_suppliers", mcp_url, api_key, 100, 25)
        f_cats = pool.submit(_fetch_cats)
        products = f_prod.result()
        customers = f_cust.result()
        suppliers = f_supp.result()
        expense_categories = f_cats.result()

    cache_key = (mcp_url, _key_fingerprint(api_key))
    with CACHE_LOCK:
        _DB_CACHE[cache_key] = {
            "products": products,
            "customers": customers,
            "suppliers": suppliers,
            "expense_categories": expense_categories,
            "fetched_at": time.time(),
            "refreshing": False,
        }
    return {
        "products": products,
        "customers": customers,
        "suppliers": suppliers,
        "expense_categories": expense_categories,
    }


def get_live_catalog(
    mcp_url: str, api_key: str, force: bool = False
) -> Dict[str, Any]:
    """Return cached live catalog with 15-min TTL + stale-while-revalidate (zero-stall!)."""
    cache_key = (mcp_url, _key_fingerprint(api_key))
    now = time.time()
    trigger_bg = False
    with CACHE_LOCK:
        entry = _DB_CACHE.get(cache_key)
        if not force and entry:
            age = now - entry["fetched_at"]
            if age >= DB_CACHE_TTL_SEC and not entry.get("refreshing"):
                entry["refreshing"] = True
                trigger_bg = True
            snap = {
                "products": list(entry["products"]),
                "customers": list(entry["customers"]),
                "suppliers": list(entry.get("suppliers", [])),
                "expense_categories": list(entry.get("expense_categories", [])),
            }
            if trigger_bg:
                threading.Thread(
                    target=_fetch_catalog_live, args=(mcp_url, api_key), daemon=True
                ).start()
            return snap

    return _fetch_catalog_live(mcp_url, api_key)


_TODAY_DATE_CACHE: Dict[Tuple[str, str], Tuple[str, float]] = {}


def _get_business_today_date(mcp_url: str, api_key: str, override_date: Optional[str] = None) -> str:
    """Resolve current business date from Next Egg cash book with 15-min cache (avoids 20s Neon RTT!)."""
    if override_date and re.match(r"^\d{4}-\d{2}-\d{2}$", str(override_date).strip()):
        return str(override_date).strip()
    cache_key = (mcp_url, _key_fingerprint(api_key))
    now = time.time()
    with CACHE_LOCK:
        cached = _TODAY_DATE_CACHE.get(cache_key)
        if cached and (now - cached[1]) < DB_CACHE_TTL_SEC:
            return cached[0]
    try:
        cb = call_mcp("get_cash_book", {}, mcp_url, api_key)
        if cb.get("ok") and isinstance(cb.get("data"), dict):
            dt = str(cb["data"].get("date") or "").strip()[:10]
            if re.match(r"^\d{4}-\d{2}-\d{2}$", dt):
                with CACHE_LOCK:
                    _TODAY_DATE_CACHE[cache_key] = (dt, time.time())
                return dt
    except Exception:
        pass
    from datetime import datetime, timedelta, timezone as dt_tz
    return datetime.now(dt_tz(timedelta(hours=6))).date().isoformat()


def build_hisab_system_prompt(mcp_url: Optional[str], api_key: Optional[str]) -> str:
    """Return fixed static Qwen3.5 SLM system prompt to keep slot-0 KV prefix 100% cacheable."""
    return HISAB_SYSTEM_PROMPT
