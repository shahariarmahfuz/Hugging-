"""Configuration, environment paths, prompts, and static Bengali/product lookup tables."""

import json
import os
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLM_TOOLS_CANDIDATES = (
    Path(__file__).resolve().parent / "slm_tools.json",
    _REPO_ROOT / "ai_server" / "slm_tools.json",
)
_SLM_TOOLS_PATH = next((p for p in _SLM_TOOLS_CANDIDATES if p.is_file()), _SLM_TOOLS_CANDIDATES[0])
with open(_SLM_TOOLS_PATH, "r", encoding="utf-8") as _f:
    SLM_TOOLS_DATA = json.load(_f)

SLM_OPENAI_TOOLS = SLM_TOOLS_DATA.get("openai_tools") or []
SLM_SYSTEM_PROMPT = str(SLM_TOOLS_DATA.get("system_prompt") or "").strip()

BASE_MODEL_DIR = os.environ.get("MODEL_DIR", "Shahariar6566/next-egg-qwen35-4b-text-bn-base")
LORA_DIR = os.environ.get("LORA_DIR", "").strip()
GGUF_PATH = os.environ.get("GGUF_PATH", "").strip()
LLAMA_SERVER_BIN = os.environ.get(
    "LLAMA_SERVER_BIN", "/content/llama.cpp/build/bin/llama-server"
).strip()
LLAMA_SERVER_PORT = int(os.environ.get("LLAMA_SERVER_PORT", "8081"))
LLAMA_CTX_SIZE = int(os.environ.get("LLAMA_CTX_SIZE", "8192"))
CPU_THREADS = int(os.environ.get("CPU_THREADS", str(max(1, os.cpu_count() or 4))))
MODEL_LABEL = os.environ.get("MODEL_LABEL", "Next Egg Qwen3.5-4B AI")

DEFAULT_TARGET_APP_URL_ENV = os.environ.get("DEFAULT_TARGET_APP_URL", "").strip().rstrip("/")
DEFAULT_TARGET_APP_URL_FILE = os.environ.get(
    "DEFAULT_TARGET_APP_URL_FILE", "/content/hisab_model/next_egg_app_url.txt"
)
NEXT_EGG_MCP_KEY_FILE = os.environ.get(
    "NEXT_EGG_MCP_KEY_FILE", "/content/next_egg_mcp_key.txt"
)
LOCAL_BACKEND_MCP_URL = os.environ.get(
    "NEXT_EGG_MCP_URL", "http://127.0.0.1:8000/api/v1/mcp?profile=slm"
)

DEFAULT_GGUF_PATH = "/app/model_assets/next-egg-qwen35-4b-q4_k_m.gguf"
DB_CACHE_TTL_SEC = 900.0
MAX_REACT_STEPS = 8
MAX_BATCH_TASKS = 45


def get_frontend_dist_dir() -> Path:
    """Resolve the built Next.js static export directory for the AI Chat UI."""
    env_dir = os.environ.get("AI_FRONTEND_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for candidate in (_REPO_ROOT / "ai_frontend" / "out", Path("/app/ai_frontend/out")):
        if candidate.is_dir():
            return candidate
    return _REPO_ROOT / "ai_frontend" / "out"


HISAB_SYSTEM_PROMPT = SLM_SYSTEM_PROMPT

WRITE_TOOLS = {
    "add_cash_sale_remainder",
    "create_sale",
    "create_collection",
    "create_expense",
    "create_cash_out",
}

CATALOG_MUTATING_TOOLS: set = set()

BN_TO_EN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BN_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
PAGE_REF_RE = re.compile(
    r"^(?:page|পাতা|পেজ|#)?\s*#?\s*(\d+)\s*(?:নং\s*পাতা|নং)?$",
    re.IGNORECASE,
)
TEST_FIXTURE_NAME_RE = re.compile(
    r"(?:Test|Cash Book|Cash Out|FIFO|MCP|[0-9a-f]{6,8}$)", re.IGNORECASE
)

PRODUCT_SYNONYM_GROUPS = [
    ("white", ("সাদা", "white", "sada", "shada")),
    ("brown", ("লাল", "বাদামি", "খয়েরি", "brown", "red", "lal")),
    ("duck", ("হাঁস", "হাঁসের", "হাস", "হাসের", "duck", "hash", "haser")),
    ("deshi", ("দেশি", "দেশী", "deshi", "desi", "local")),
    ("quail", ("কোয়েল", "কোয়েল", "quail", "koyel")),
    ("broken", ("ভাঙা", "ভাঙ্গা", "ড্যামেজ", "broken", "crack", "damage")),
]

BN_MATRA_MAP = {
    "া": "a", "ি": "i", "ী": "i", "ু": "u", "ূ": "u",
    "ৃ": "ri", "ে": "e", "ৈ": "oi", "ো": "o", "ৌ": "ou",
}
BN_INDEP_VOWEL_MAP = {
    "অ": "o", "আ": "a", "ই": "i", "ঈ": "i", "উ": "u",
    "ঊ": "u", "ঋ": "ri", "এ": "e", "ঐ": "oi", "ও": "o", "ঔ": "ou",
}
BN_CONSONANT_MAP = {
    "ক": "k", "খ": "kh", "গ": "g", "ঘ": "gh", "ঙ": "ng",
    "চ": "ch", "ছ": "ch", "জ": "j", "ঝ": "jh", "ঞ": "n",
    "ট": "t", "ঠ": "th", "ড": "d", "ঢ": "dh", "ণ": "n",
    "ত": "t", "থ": "th", "দ": "d", "ধ": "dh", "ন": "n",
    "প": "p", "ফ": "f", "ব": "b", "ভ": "bh", "ম": "m",
    "য": "j", "র": "r", "ল": "l", "শ": "sh", "ষ": "sh",
    "স": "s", "হ": "h", "ড়": "r", "ঢ়": "rh", "য়": "y",
    "ৎ": "t", "ং": "ng", "ঃ": "h", "ঁ": "",
}
