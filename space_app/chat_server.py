"""Thin entrypoint for the modular Next Egg AI Agent server (`ai_server/`)."""

import os
import uvicorn

from ai_server import app, create_app
from ai_server.config import HISAB_SYSTEM_PROMPT, MODEL_LABEL, WRITE_TOOLS
from ai_server.model_engine import init_model

__all__ = [
    "app",
    "create_app",
    "init_model",
    "HISAB_SYSTEM_PROMPT",
    "MODEL_LABEL",
    "WRITE_TOOLS",
]


def main() -> None:
    """Initialize LLM runtime (GGUF llama-server or Transformers+PEFT) and run Uvicorn."""
    init_model()
    host = os.environ.get("CHAT_SERVER_HOST", "127.0.0.1")
    port = int(os.environ.get("CHAT_SERVER_PORT", "7860"))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
