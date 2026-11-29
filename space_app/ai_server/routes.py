"""FastAPI routes and static Next.js frontend serving for Next Egg AI."""

import copy
import json
import queue
import secrets
import threading
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import LOCAL_BACKEND_MCP_URL, MODEL_LABEL, get_frontend_dist_dir
from .formatter import format_mcp_result_bn
from .mcp_client import (
    _load_mcp_key,
    call_mcp,
    call_mcp_raw,
    get_default_target_app_url,
    get_live_catalog,
    invalidate_db_cache,
    resolve_target_connection,
)
from .model_engine import get_model_status
from .normalizer import normalize_args_with_live_db
from .pipeline import ApprovalContext, _execute_chat_pipeline, resolve_pending_approval
from .schemas import ApprovalDecisionRequest, ChatRequest, CommitRequest, TestConnectionRequest

router = APIRouter()

_FALLBACK_HTML = """<!DOCTYPE html>
<html lang="bn">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Next Egg AI</title>
  <style>
    body { margin: 0; background: #0c0d10; color: #eceef3; font-family: system-ui, sans-serif;
           display: grid; place-items: center; min-height: 100vh; padding: 20px; }
    .card { max-width: 460px; background: #16171c; border: 1px solid #2a2d36;
            border-radius: 16px; padding: 24px; line-height: 1.6; }
    code { background: #1d2028; padding: 2px 6px; border-radius: 6px; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Next Egg AI API Ready</h2>
    <p>Next.js frontend build (<code>ai_frontend/out</code>) not found on disk yet.</p>
    <p>Build with <code>cd ai_frontend &amp;&amp; npm run build</code> or query <code>/health</code> &amp; <code>/api/chat</code> directly.</p>
  </div>
</body>
</html>
"""


def mount_frontend_assets(app: FastAPI) -> None:
    """Mount built Next.js static assets (/_next, etc.) when ai_frontend/out is present."""
    dist_dir = get_frontend_dist_dir()
    next_assets = dist_dir / "_next"
    if next_assets.is_dir():
        app.mount("/_next", StaticFiles(directory=str(next_assets)), name="next_static")


@router.get("/")
def index():
    """Serve the built Next.js AI Chat frontend (or a minimal fallback if unbuilt)."""
    index_file = get_frontend_dist_dir() / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file), headers={"Cache-Control": "no-cache"})
    return HTMLResponse(content=_FALLBACK_HTML)


@router.get("/ai")
@router.get("/ai/")
def ai_redirect():
    """Redirect /ai and /ai/ cleanly to root `/` in standalone Kaggle/tunnel mode."""
    return RedirectResponse(url="/", status_code=302)


@router.get("/health")
def health():
    """Return model runtime status, LoRA/GGUF version, and default MCP connectivity."""
    default_url = get_default_target_app_url()
    has_key = bool(_load_mcp_key())
    m_status = get_model_status()
    return {
        "status": "ok",
        "model": MODEL_LABEL,
        "device": m_status["device"],
        "lora": m_status["lora"],
        "lora_version": m_status["lora_version"],
        "default_target_app_url": default_url,
        "mcp_connected": bool((default_url or LOCAL_BACKEND_MCP_URL) and has_key),
        "frontend_ready": (get_frontend_dist_dir() / "index.html").is_file(),
        "perf": m_status.get("perf"),
    }


@router.post("/api/test-connection")
def test_connection(req: TestConnectionRequest):
    """Verify live MCP connectivity (initialize + tools/list) against target URL or mcpServers JSON."""
    try:
        mcp_url, api_key, app_url = resolve_target_connection(
            req.target_url, req.mcp_api_key, req.mcp_config_json
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    init_res = call_mcp_raw(
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "nextegg-ai-agent", "version": "2.0"},
        },
        mcp_url,
        api_key,
    )
    if not init_res.get("ok"):
        return {
            "ok": False,
            "mcp_url": mcp_url,
            "app_url": app_url,
            "error": init_res.get("error") or "Initialize failed.",
        }

    tools_res = call_mcp_raw("tools/list", {}, mcp_url, api_key)
    tools_count = 0
    if tools_res.get("ok") and isinstance(tools_res.get("data"), dict):
        tools_count = len(tools_res["data"].get("tools") or [])

    threading.Thread(
        target=get_live_catalog, args=(mcp_url, api_key, True), daemon=True
    ).start()

    return {
        "ok": True,
        "mcp_url": mcp_url,
        "app_url": app_url,
        "server_info": (init_res.get("data") or {}).get("serverInfo"),
        "tools_count": tools_count,
        "error": None,
    }


@router.post("/api/chat")
def chat(req: ChatRequest):
    """Non-streaming JSON endpoint for API/smoke-test callers."""
    return _execute_chat_pipeline(req, emit=None)


@router.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    """Stream live tokens, step progress, approval gates, and final structured payload via NDJSON."""
    ev_queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    cancel_event = threading.Event()
    approval_ctx = ApprovalContext(auto_approve=req.auto_approve, cancel_event=cancel_event)

    def _worker():
        try:
            payload = _execute_chat_pipeline(req, emit=ev_queue.put, approval_ctx=approval_ctx)
            ev_queue.put({"type": "done", "payload": payload})
        except HTTPException as exc:
            ev_queue.put({"type": "error", "detail": str(exc.detail)})
        except Exception as exc:
            ev_queue.put({"type": "error", "detail": str(exc)})
        finally:
            ev_queue.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _ndjson_iter():
        try:
            while True:
                try:
                    item = ev_queue.get(timeout=15.0)
                except queue.Empty:
                    yield '{"type":"ping"}\n'
                    continue
                if item is None:
                    break
                yield json.dumps(item, ensure_ascii=False, default=str) + "\n"
        finally:
            cancel_event.set()

    return StreamingResponse(
        _ndjson_iter(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/chat/approve")
def approve_action(req: ApprovalDecisionRequest):
    """Resolve a paused Normal Mode write-action approval prompt."""
    if not resolve_pending_approval(req.approval_id, req.decision):
        raise HTTPException(status_code=404, detail="Approval request expired or already resolved.")
    return {"ok": True, "approval_id": req.approval_id, "decision": req.decision}


@router.post("/api/commit")
def commit_batch(req: CommitRequest):
    """Execute 1-tap commit_daily_batch remotely against configured target server."""
    try:
        mcp_url, api_key, _ = resolve_target_connection(
            req.target_url, req.mcp_api_key, req.mcp_config_json
        )
    except ValueError as exc:
        return {
            "ok": False,
            "summary_bn": f"❌ কানেকশন সেটিংস এরর: {exc}",
            "tool": "commit_daily_batch",
            "arguments": req.arguments,
            "mcp_result": {"ok": False, "is_error": True, "data": {}, "error": str(exc)},
        }

    commit_args = copy.deepcopy(req.arguments or {})
    commit_args["idempotency_key"] = f"agent-{int(time.time())}-{secrets.token_hex(3)}"
    commit_args.setdefault("require_cash_match", False)

    norm_args, mapping_notes = normalize_args_with_live_db(
        "commit_daily_batch", commit_args, mcp_url, api_key
    )
    mcp_res = call_mcp("commit_daily_batch", norm_args, mcp_url, api_key)
    if mcp_res.get("ok"):
        invalidate_db_cache(mcp_url, api_key)

    summary_bn = format_mcp_result_bn(
        "commit_daily_batch", norm_args, mcp_res, mapping_notes
    )
    return {
        "ok": bool(mcp_res.get("ok")),
        "summary_bn": summary_bn,
        "tool": "commit_daily_batch",
        "arguments": norm_args,
        "mcp_result": mcp_res,
    }
