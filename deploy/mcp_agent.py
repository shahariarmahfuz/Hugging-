#!/usr/bin/env python3
"""
Production lightweight MCP agent connecting a local Qwen3.5-4B llama-server
(e.g. Hugging Face Spaces CPU Basic 16 GB) to the next_egg Remote MCP Server (/api/v1/mcp?profile=slm).
Uses only Python stdlib so zero extra runtime dependencies are required.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOLS_FILE = WORKSPACE_ROOT / "schemas" / "slm_tools.json"

_AUDIT_KEYWORDS = (
    "সামারি",
    "summary",
    "মিল",
    "কেন",
    "অডিট",
    "হিসাব মিল",
    "ক্যাশ আউট হয়েছে",
    "ক্যাশ আউট হয়নি",
    "দুইটা",
    "সব মিলিয়ে",
)


def _post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: float = 180.0) -> Dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_txt = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} calling {url}: {err_txt}") from exc


class NextEggMcpClient:
    """Minimal Streamable HTTP JSON-RPC 2.0 client for next_egg /api/v1/mcp?profile=slm."""

    def __init__(self, mcp_url: str, api_key: str) -> None:
        self.mcp_url = mcp_url if "profile=" in mcp_url else (f"{mcp_url}&profile=slm" if "?" in mcp_url else f"{mcp_url}?profile=slm")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self._req_id = 0

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._req_id += 1
        res = _post_json(
            self.mcp_url,
            {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}},
            headers=self.headers,
            timeout=60.0,
        )
        if "error" in res:
            raise RuntimeError(f"MCP error {res['error']}")
        return res.get("result") or {}

    def list_openai_tools(self) -> List[Dict[str, Any]]:
        tools = self._rpc("tools/list").get("tools") or []
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
        ]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        sc = res.get("structuredContent")
        if sc is not None:
            return json.dumps(sc, ensure_ascii=False, separators=(",", ":"))
        content = res.get("content") or []
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))


class EggShopAgent:
    """Multi-turn tool-calling agent with per-turn Thinking/Fast toggle for Qwen3.5-4B on CPU."""

    def __init__(
        self,
        *,
        llm_base_url: str,
        llm_model: str,
        mcp_url: str,
        mcp_api_key: str,
        system_prompt: Optional[str] = None,
        max_tool_hops: int = 5,
    ) -> None:
        self.chat_url = f"{llm_base_url.rstrip('/')}/chat/completions"
        self.llm_model = llm_model
        self.mcp = NextEggMcpClient(mcp_url, mcp_api_key)
        self.max_tool_hops = max_tool_hops
        self.openai_tools = self.mcp.list_openai_tools()
        if system_prompt:
            self.system_prompt = system_prompt
        elif DEFAULT_TOOLS_FILE.is_file():
            self.system_prompt = json.loads(DEFAULT_TOOLS_FILE.read_text(encoding="utf-8"))["system_prompt"]
        else:
            self.system_prompt = "You are the Next Egg AI Shop Assistant. Always reply concisely in Bengali."
        self.history: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]

    @staticmethod
    def should_think(user_text: str, explicit_mode: str = "auto") -> bool:
        if explicit_mode == "think":
            return True
        if explicit_mode == "fast":
            return False
        low = user_text.lower()
        return any(kw in low for kw in _AUDIT_KEYWORDS)

    def chat(self, user_text: str, mode: str = "auto") -> str:
        self.history.append({"role": "user", "content": user_text})
        enable_thinking = self.should_think(user_text, explicit_mode=mode)

        for _ in range(self.max_tool_hops):
            payload = {
                "model": self.llm_model,
                "messages": self.history,
                "tools": self.openai_tools,
                "temperature": 1.0 if enable_thinking else 0.7,
                "top_p": 0.95 if enable_thinking else 0.8,
                "presence_penalty": 1.5,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
            resp = _post_json(self.chat_url, payload, timeout=240.0)
            msg = resp["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []

            assistant_entry: Dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content") or "",
            }
            # Preserve reasoning_content during Qwen3.5 multi-turn tool loops
            if msg.get("reasoning_content"):
                assistant_entry["reasoning_content"] = msg["reasoning_content"]
            if tool_calls:
                assistant_entry["tool_calls"] = tool_calls
            self.history.append(assistant_entry)

            if not tool_calls:
                return assistant_entry["content"]

            for tc in tool_calls:
                fn = tc.get("function") or {}
                tname = fn.get("name", "")
                raw_args = fn.get("arguments") or {}
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        parsed_args = {}
                else:
                    parsed_args = raw_args
                tool_out = self.mcp.call_tool(tname, parsed_args)
                self.history.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "name": tname,
                    "content": tool_out,
                })

        return "দুঃখিত, ধাপ সংখ্যা সীমা অতিক্রম করেছে। অনুগ্রহ করে প্রশ্নটি আরেকটু সংক্ষেপে লিখুন।"


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive CLI for EggShopAgent (Qwen3.5-4B + Next Egg MCP)")
    parser.add_argument("--llm-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "qwen3.5-4b"))
    parser.add_argument("--mcp-url", default=os.environ.get("NEXT_EGG_MCP_URL", ""))
    parser.add_argument("--mcp-key", default=os.environ.get("NEXT_EGG_MCP_KEY", ""))
    parser.add_argument("--mode", choices=["auto", "fast", "think"], default="auto")
    args = parser.parse_args()

    if not args.mcp_url or not args.mcp_key:
        print("Provide --mcp-url & --mcp-key (or set NEXT_EGG_MCP_URL & NEXT_EGG_MCP_KEY).", file=sys.stderr)
        return 2

    agent = EggShopAgent(
        llm_base_url=args.llm_url,
        llm_model=args.llm_model,
        mcp_url=args.mcp_url,
        mcp_api_key=args.mcp_key,
    )
    print(f"Connected! Loaded {len(agent.openai_tools)} slm_compact tools. Type /quit to exit.")
    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line in ("/quit", "/exit"):
            break
        if line == "/reset":
            agent.history = [{"role": "system", "content": agent.system_prompt}]
            print("[History cleared]")
            continue
        reply = agent.chat(line, mode=args.mode)
        print(f"\nAI> {reply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
