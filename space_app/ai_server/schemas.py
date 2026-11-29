"""Pydantic request/response schemas for the Next Egg AI Chat API."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single conversation turn."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=16000)


class ChatRequest(BaseModel):
    """Unified chat inference request with optional target server URL, key, or mcpServers JSON."""

    messages: List[ChatMessage] = Field(..., min_length=1)
    mode: Literal["chat", "hisab"] = "hisab"
    thinking: bool = False
    auto_approve: bool = True
    max_new_tokens: int = 768
    target_url: Optional[str] = None
    mcp_api_key: Optional[str] = None
    mcp_config_json: Optional[str] = None


class ApprovalDecisionRequest(BaseModel):
    """User decision resolving a paused Normal Mode write-tool approval request."""

    approval_id: str = Field(..., min_length=4, max_length=64)
    decision: Literal["approve", "approve_turn", "approve_turbo", "reject"]


class CommitRequest(BaseModel):
    """Direct 1-tap commit request wrapping commit_daily_batch arguments."""

    arguments: Dict[str, Any] = Field(...)
    target_url: Optional[str] = None
    mcp_api_key: Optional[str] = None
    mcp_config_json: Optional[str] = None


class TestConnectionRequest(BaseModel):
    """Connection test payload targeting any Next Egg server URL or mcpServers JSON."""

    target_url: Optional[str] = None
    mcp_api_key: Optional[str] = None
    mcp_config_json: Optional[str] = None
