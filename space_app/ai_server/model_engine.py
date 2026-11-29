"""Fast text-only LLM inference runtime (zero-torch GGUF llama-server + lazy GPU Transformers fallback)."""

import atexit
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    BASE_MODEL_DIR,
    CPU_THREADS,
    DEFAULT_GGUF_PATH,
    GGUF_PATH as _CONFIG_GGUF_PATH,
    HISAB_SYSTEM_PROMPT,
    LLAMA_CTX_SIZE,
    LLAMA_SERVER_BIN,
    LLAMA_SERVER_PORT,
    LORA_DIR,
    SLM_OPENAI_TOOLS,
)

LLAMA_SERVER_URL = f"http://127.0.0.1:{LLAMA_SERVER_PORT}"
SLOT_SAVE_DIR = os.environ.get("LLAMA_SLOT_SAVE_DIR", "/tmp/llama_slots")
AGENT_PREFIX_SLOT_FILE = "qwen35_agent_prefix.bin"
GEN_LOCK = threading.Lock()
_INIT_LOCK = threading.Lock()

_INITIALIZED = False
_LLAMA_PROC: Optional[subprocess.Popen] = None
_GGUF_PATH: str = _CONFIG_GGUF_PATH
USE_GGUF: bool = bool(_GGUF_PATH)
IS_GEMMA4: bool = False
DEVICE_NAME: str = "CPU (uninitialized)"
LORA_LOADED: bool = False
LORA_VERSION: Optional[str] = None
QWEN35_STOPS = ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]

_AGENT_PREFIX_STR: Optional[str] = None
_LAST_SLOT_CONTAINS_AGENT_PREFIX: bool = False
_LAST_TURN_PREFIX: str = ""
_PERF_STATS: Dict[str, Any] = {
    "llama_flags": [],
    "warmup_sec": None,
    "slot_save_ok": False,
    "slot_save_n": 0,
    "slot_restore_count": 0,
    "last_cache_n": None,
    "last_prompt_n": None,
    "last_prompt_sec": None,
    "last_predicted_n": None,
    "last_eval_sec": None,
    "repetition_breaks": 0,
}

tokenizer: Any = None
processor: Any = None
model: Any = None


def _render_qwen_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts).strip()
    return str(content).strip()


def format_qwen35_chat_prompt(
    messages: List[Dict[str, Any]],
    openai_tools: Optional[List[Dict[str, Any]]] = None,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> str:
    """Exact bit-for-bit pure-Python Qwen3.5 chat + XML tool template (avoids torch/transformers on CPU!)."""
    tools = SLM_OPENAI_TOOLS if openai_tools is None else openai_tools
    num_sys = 0
    merged_system = ""
    if messages and messages[0].get("role") in ("system", "developer"):
        first = _render_qwen_content(messages[0].get("content"))
        if len(messages) > 1 and messages[1].get("role") in ("system", "developer"):
            second = _render_qwen_content(messages[1].get("content"))
            merged_system = first + "\n" + second
            num_sys = 2
        else:
            merged_system = first
            num_sys = 1

    out: List[str] = []
    if tools:
        out.append("<|im_start|>system\n")
        out.append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for t in tools:
            out.append("\n" + json.dumps(t, ensure_ascii=False))
        out.append("\n</tools>")
        out.append(
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=example_function_name>\n"
            "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
            "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
            "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"
        )
        if merged_system:
            out.append("\n\n" + merged_system)
        out.append("<|im_end|>\n")
    elif merged_system:
        out.append("<|im_start|>system\n" + merged_system + "<|im_end|>\n")

    multi_step_tool = True
    last_query_index = len(messages) - 1
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if multi_step_tool and msg.get("role") == "user":
            c = _render_qwen_content(msg.get("content"))
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                multi_step_tool = False
                last_query_index = index

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if idx < num_sys or role in ("system", "developer"):
            continue
        content = _render_qwen_content(msg.get("content"))
        if role == "user":
            out.append("<|im_start|>user\n" + content + "<|im_end|>\n")
        elif role == "assistant":
            reasoning = msg.get("reasoning_content")
            if not isinstance(reasoning, str):
                reasoning = ""
                if "</think>" in content:
                    reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = content.split("</think>")[-1].lstrip("\n")
            reasoning = reasoning.strip()
            raw_body = msg.get("raw_qwen_content")
            if isinstance(raw_body, str) and raw_body:
                if idx > last_query_index:
                    out.append(f"<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{raw_body}<|im_end|>\n")
                else:
                    out.append(f"<|im_start|>assistant\n{raw_body}<|im_end|>\n")
                continue
            if idx > last_query_index:
                out.append(f"<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}")
            else:
                out.append(f"<|im_start|>assistant\n{content}")
            tcs = msg.get("tool_calls") or []
            for loop_i, tc in enumerate(tcs):
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                prefix = ("\n\n<tool_call>\n" if content.strip() else "<tool_call>\n") if loop_i == 0 else "\n<tool_call>\n"
                fname = str(fn.get("name") or "")
                out.append(f"{prefix}<function={fname}>\n")
                if isinstance(args, dict):
                    for k, v in args.items():
                        v_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
                        out.append(f"<parameter={k}>\n{v_str}\n</parameter>\n")
                out.append("</function>\n</tool_call>")
            out.append("<|im_end|>\n")
        elif role == "tool":
            prev_role = messages[idx - 1].get("role") if idx > 0 else None
            next_role = messages[idx + 1].get("role") if idx + 1 < len(messages) else None
            if idx > 0 and prev_role != "tool":
                out.append("<|im_start|>user")
            out.append("\n<tool_response>\n" + content + "\n</tool_response>")
            if (idx + 1 < len(messages) and next_role != "tool") or (idx == len(messages) - 1):
                out.append("<|im_end|>\n")

    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        out.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
    return "".join(out)


def format_gemma4_chat_prompt(messages: List[Dict[str, Any]], thinking: bool = False) -> str:
    """Backward-compatible wrapper delegating to exact Qwen3.5 formatter."""
    return format_qwen35_chat_prompt(messages, openai_tools=SLM_OPENAI_TOOLS, enable_thinking=thinking)


def get_agent_shared_prefix() -> str:
    """Return the exact static Qwen3.5 system+tools prefix shared by all Agent turns."""
    global _AGENT_PREFIX_STR
    if _AGENT_PREFIX_STR is None:
        _AGENT_PREFIX_STR = format_qwen35_chat_prompt(
            [{"role": "system", "content": HISAB_SYSTEM_PROMPT}],
            openai_tools=SLM_OPENAI_TOOLS,
            enable_thinking=False,
            add_generation_prompt=False,
        )
    return _AGENT_PREFIX_STR


def _slot_action(action: str, filename: str, timeout: float = 30.0) -> Optional[Dict[str, Any]]:
    """Invoke llama-server /slots/0?action=save|restore inside /tmp RAM-backed storage."""
    try:
        req = urllib.request.Request(
            f"{LLAMA_SERVER_URL}/slots/0?action={action}",
            data=json.dumps({"filename": filename}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"ok": True}
    except Exception as exc:
        print(f"[WARN] llama-server slot {action} failed: {exc}", flush=True)
        return None


def _warmup_kv_cache() -> None:
    """Pre-fill exact static Qwen3.5 system+tools prefix into slot-0 and snapshot to RAM-backed disk."""
    global _LAST_SLOT_CONTAINS_AGENT_PREFIX, _LAST_TURN_PREFIX
    try:
        prefix_prompt = get_agent_shared_prefix()
        print("[AI] Starting background Qwen3.5 prefix warmup (timeout=900s)...", flush=True)
        t0 = time.perf_counter()
        with GEN_LOCK:
            for n_pred in (0, 1):
                payload = {
                    "prompt": prefix_prompt,
                    "n_predict": n_pred,
                    "temperature": 0.0,
                    "cache_prompt": True,
                    "id_slot": 0,
                    "stop": QWEN35_STOPS,
                    "stream": False,
                }
                req = urllib.request.Request(
                    f"{LLAMA_SERVER_URL}/completion",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=900) as resp:
                        resp.read()
                    break
                except urllib.error.HTTPError as he:
                    if n_pred == 0 and he.code == 400:
                        continue
                    raise
            save_res = _slot_action("save", AGENT_PREFIX_SLOT_FILE)
            if isinstance(save_res, dict) and ("n_saved" in save_res or save_res.get("ok")):
                _PERF_STATS["slot_save_ok"] = True
                _PERF_STATS["slot_save_n"] = int(save_res.get("n_saved") or 0)
            _LAST_SLOT_CONTAINS_AGENT_PREFIX = True
            _LAST_TURN_PREFIX = prefix_prompt
        dt = round(time.perf_counter() - t0, 2)
        _PERF_STATS["warmup_sec"] = dt
        print(
            f"[AI] Qwen3.5 static prefix warmed in {dt:.2f}s (slot_save_ok={_PERF_STATS['slot_save_ok']}, n_saved={_PERF_STATS['slot_save_n']}).",
            flush=True,
        )
    except Exception as exc:
        print(f"[AI] KV warmup skipped: {exc}", flush=True)


def _launch_llama_once(gguf_path: str, extra_flags: Optional[List[str]] = None) -> None:
    """Spawn text-only llama-server and wait for /health."""
    global _LLAMA_PROC
    try:
        subprocess.run(
            ["pkill", "-f", f"llama-server.*--port {LLAMA_SERVER_PORT}"],
            check=False,
        )
    except FileNotFoundError:
        pass
    time.sleep(0.5)

    log_path = os.environ.get("LLAMA_SERVER_LOG", "/tmp/llama_server.log")
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    cmd = [
        LLAMA_SERVER_BIN,
        "-m", gguf_path,
        "--host", "127.0.0.1",
        "--port", str(LLAMA_SERVER_PORT),
        "-c", str(LLAMA_CTX_SIZE),
        "-t", str(CPU_THREADS),
        "-tb", str(CPU_THREADS),
        "-np", "1",
        "-b", "512",
        "-ub", os.environ.get("LLAMA_UBATCH_SIZE", "256"),
    ]
    if extra_flags:
        cmd.extend(extra_flags)

    log_f = open(log_path, "w", encoding="utf-8")
    _LLAMA_PROC = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    log_f.close()

    for _ in range(150):
        if _LLAMA_PROC.poll() is not None:
            tail = open(log_path, "r", errors="replace").read()[-2000:]
            raise RuntimeError(
                f"llama-server exited early ({_LLAMA_PROC.returncode}):\n{tail}"
            )
        try:
            with urllib.request.urlopen(f"{LLAMA_SERVER_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("Timed out waiting for llama-server /health.")


def _start_llama_cpp_server(gguf_path: str) -> None:
    """Launch text-only llama-server with DeltaNet checkpoints + Q8_0 KV cache + Flash Attention."""
    if not os.path.isfile(gguf_path):
        raise RuntimeError(f"GGUF model file not found: {gguf_path}")
    if not os.path.isfile(LLAMA_SERVER_BIN):
        raise RuntimeError(f"llama-server binary not found: {LLAMA_SERVER_BIN}")

    os.makedirs(SLOT_SAVE_DIR, exist_ok=True)
    opt_checkpoint_flags = [
        "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
        "-cms", "0", "-ctxcp", "32", "-cram", "1536",
        "--slot-save-path", SLOT_SAVE_DIR,
    ]
    opt_basic_flags = ["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"]
    for flags in (opt_checkpoint_flags, opt_basic_flags, None):
        try:
            _launch_llama_once(gguf_path, extra_flags=flags)
            _PERF_STATS["llama_flags"] = list(flags or [])
            print(f"[AI] llama-server started (flags={_PERF_STATS['llama_flags']}).", flush=True)
            return
        except Exception as exc:
            if flags is None:
                raise
            print(f"[WARN] llama-server flags {flags} failed ({exc}); trying fallback...", flush=True)


def _stop_llama_cpp_server() -> None:
    """Cleanly terminate llama-server subprocess on exit."""
    if _LLAMA_PROC is not None and _LLAMA_PROC.poll() is None:
        try:
            _LLAMA_PROC.terminate()
            _LLAMA_PROC.wait(timeout=5)
        except Exception:
            pass


def init_model() -> None:
    """Initialize lightweight zero-torch GGUF llama-server (or GPU Transformers+PEFT when no GGUF)."""
    global _INITIALIZED, _GGUF_PATH, USE_GGUF, IS_GEMMA4
    global DEVICE_NAME, LORA_LOADED, LORA_VERSION
    global tokenizer, processor, model

    if _INITIALIZED:
        return
    with _INIT_LOCK:
        if _INITIALIZED:
            return

        gguf_path = _GGUF_PATH or os.environ.get("GGUF_PATH", "").strip()
        if not gguf_path:
            for cand in (
                DEFAULT_GGUF_PATH,
                "/content/hisab_model/next-egg-v4.7-q8_0.gguf",
                "/content/hisab_model/next-egg-v4.6-q8_0.gguf",
                "/content/hisab_model/next-egg-v4.6-q4_k_m.gguf",
            ):
                if os.path.isfile(cand):
                    gguf_path = cand
                    break

        _GGUF_PATH = gguf_path
        USE_GGUF = bool(gguf_path)

        # Fast zero-torch GGUF path: saves ~450 MB RAM and boots in <1s!
        if USE_GGUF:
            IS_GEMMA4 = True
            processor = None
            tokenizer = None
            model = None
            _start_llama_cpp_server(gguf_path)
            atexit.register(_stop_llama_cpp_server)
            DEVICE_NAME = f"CPU GGUF ({CPU_THREADS} threads)"
            LORA_LOADED = True
            LORA_VERSION = os.path.basename(gguf_path)
            _INITIALIZED = True
            threading.Thread(target=_warmup_kv_cache, daemon=True).start()
            return

        # GPU Transformers + PEFT path (only imported when running non-GGUF on CUDA)
        import torch
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoProcessor,
            AutoTokenizer,
            BitsAndBytesConfig,
            Gemma4ForConditionalGeneration,
        )

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(
            including_emulation=False
        )
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        default_dtype_name = "bfloat16" if use_bf16 else "float16"
        bnb_compute_name = os.environ.get("BNB_COMPUTE_DTYPE", default_dtype_name).lower()
        dtype = dtype_map.get(bnb_compute_name, torch.float16)
        DEVICE_NAME = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )

        model_cfg = AutoConfig.from_pretrained(BASE_MODEL_DIR)
        IS_GEMMA4 = getattr(model_cfg, "model_type", "") == "gemma4"

        if IS_GEMMA4:
            processor = AutoProcessor.from_pretrained(BASE_MODEL_DIR)
            tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
            model = Gemma4ForConditionalGeneration.from_pretrained(
                BASE_MODEL_DIR,
                quantization_config=bnb_config,
                dtype=dtype,
                device_map="auto",
            )
        else:
            processor = None
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_DIR,
                dtype=dtype,
                device_map="auto",
            )

        LORA_LOADED = False
        LORA_VERSION = None
        if LORA_DIR:
            from peft import PeftModel
            try:
                import peft.import_utils as _piu
                import peft.tuners.lora.torchao as _pt
                _piu.is_torchao_available = lambda: False
                _pt.is_torchao_available = lambda: False
            except Exception:
                pass

            model = PeftModel.from_pretrained(model, LORA_DIR)
            LORA_LOADED = True
            LORA_VERSION = (
                os.path.basename(os.path.normpath(LORA_DIR))
                if os.path.isdir(LORA_DIR)
                else LORA_DIR.rstrip("/").split("/")[-1]
            )
        model.eval()
        _INITIALIZED = True


def get_model_status() -> Dict[str, Any]:
    """Return current runtime status and KV cache telemetry without forcing heavy initialization."""
    return {
        "initialized": _INITIALIZED,
        "device": DEVICE_NAME,
        "lora": LORA_LOADED,
        "lora_version": LORA_VERSION,
        "use_gguf": USE_GGUF,
        "perf": dict(_PERF_STATS),
    }


class _Qwen35StreamDemux:
    """Demultiplex live Qwen3.5 tokens into thought, thought_done, and clean Bengali answer_delta events (zero XML leak)."""

    _TAGS = ("<tool_call>", "<think>", "</think>", "<|im_end|>", "<|endoftext|>", "<|im_start|>")

    def __init__(self, emit: Any, thinking: bool) -> None:
        self.emit = emit
        self.thinking = thinking
        self.phase = "in_thought" if thinking else "answer"
        self.buf = ""
        self.leading_stripped = False

    def _emit_thought(self, text: str) -> None:
        if text:
            self.emit({"type": "thought", "delta": text})

    def _emit_answer(self, text: str) -> None:
        if not self.leading_stripped:
            text = text.lstrip("\n")
            if not text:
                return
            self.leading_stripped = True
        self.emit({"type": "answer_delta", "delta": text})

    def _flush_answer_safe(self) -> None:
        while self.buf and self.phase == "answer":
            lt = self.buf.find("<")
            if lt < 0:
                self._emit_answer(self.buf)
                self.buf = ""
                return
            if lt > 0:
                self._emit_answer(self.buf[:lt])
                self.buf = self.buf[lt:]

            # Check complete tag matches first
            if self.buf.startswith("<tool_call"):
                if ">" in self.buf:
                    self.phase = "swallow_tool"
                    self.buf = ""
                return
            if self.buf.startswith("<think>"):
                self.buf = self.buf[len("<think>"):].lstrip("\n")
                self.phase = "in_thought"
                self.leading_stripped = False
                return
            if self.buf.startswith("</think>"):
                self.emit({"type": "thought_done"})
                self.buf = self.buf[len("</think>"):].lstrip("\n")
                self.leading_stripped = False
                continue
            stop_hit = next((st for st in QWEN35_STOPS if self.buf.startswith(st)), None)
            if stop_hit:
                self.phase = "done"
                self.buf = ""
                return

            # Still a prefix of one of our control tags? Wait for more tokens.
            could_be_tag = any(
                tag.startswith(self.buf) for tag in self._TAGS
            ) or self.buf.startswith("<tool_call") and len(self.buf) < 12
            if could_be_tag and len(self.buf) < 16:
                return

            # Literal '<' in normal text
            self._emit_answer(self.buf[0])
            self.buf = self.buf[1:]

    def feed(self, delta: str) -> None:
        if not delta or self.phase in ("swallow_tool", "done"):
            return
        self.buf += delta
        while self.buf and self.phase in ("in_thought", "answer"):
            if self.phase == "in_thought":
                close_idx = self.buf.find("</think>")
                if close_idx >= 0:
                    self._emit_thought(self.buf[:close_idx])
                    self.emit({"type": "thought_done"})
                    self.buf = self.buf[close_idx + len("</think>"):].lstrip("\n")
                    self.phase = "answer"
                    self.leading_stripped = False
                    continue
                keep = len("</think>")
                if len(self.buf) > keep:
                    self._emit_thought(self.buf[:-keep])
                    self.buf = self.buf[-keep:]
                break
            elif self.phase == "answer":
                prev_len = len(self.buf)
                self._flush_answer_safe()
                if len(self.buf) == prev_len:
                    break

    def finish(self) -> None:
        if self.phase == "in_thought":
            if self.buf:
                self._emit_thought(self.buf)
                self.buf = ""
            self.emit({"type": "thought_done"})
        elif self.phase == "answer" and self.buf:
            if not any(tag.startswith(self.buf) for tag in ("<tool_call>", "<|im_end|>", "<|endoftext|>", "<|im_start|>")):
                self._emit_answer(self.buf)
            self.buf = ""


_StreamEventDemux = _Qwen35StreamDemux


_REPEAT_CHAR_RE = re.compile(r"(.{1,4}?)\1{13,}$", re.DOTALL)
_REPEAT_PHRASE_RE = re.compile(r"(.{5,40}?)\1{4,}$", re.DOTALL)


def _strip_repetition_tail(text: str) -> Tuple[str, bool]:
    """Detect and trim degenerate token repetition loops (e.g. 'য়য়য়য়...') cleanly."""
    if not text or len(text) < 16:
        return text, False
    tail = text[-400:]
    prefix = text[:-len(tail)]
    for pat in (_REPEAT_CHAR_RE, _REPEAT_PHRASE_RE):
        m = pat.search(tail)
        if m:
            unit = m.group(1)
            cleaned = (prefix + tail[:m.start()] + unit).rstrip()
            return cleaned, True
    return text, False


def _record_gguf_timings(tim: Optional[Dict[str, Any]], elapsed: float) -> None:
    """Update lightweight KV-cache & throughput telemetry from llama-server response timings."""
    if not isinstance(tim, dict):
        return
    if "cache_n" in tim:
        _PERF_STATS["last_cache_n"] = int(tim.get("cache_n") or 0)
    if "prompt_n" in tim:
        _PERF_STATS["last_prompt_n"] = int(tim.get("prompt_n") or 0)
    if "prompt_ms" in tim:
        _PERF_STATS["last_prompt_sec"] = round(float(tim.get("prompt_ms") or 0.0) / 1000.0, 2)
    if "predicted_n" in tim:
        _PERF_STATS["last_predicted_n"] = int(tim.get("predicted_n") or 0)
    if "predicted_ms" in tim:
        _PERF_STATS["last_eval_sec"] = round(float(tim.get("predicted_ms") or 0.0) / 1000.0, 2)
    else:
        _PERF_STATS["last_eval_sec"] = round(elapsed, 2)


def _generate_gguf_turn(
    messages: List[Dict[str, Any]],
    max_new_tokens: int,
    thinking: bool,
    emit: Optional[Any] = None,
    step_num: int = 1,
    openai_tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, int, float]:
    """Run one deterministic Qwen3.5 LLM turn via local llama-server with DeltaNet slot restore & loop breaker."""
    global _LAST_SLOT_CONTAINS_AGENT_PREFIX, _LAST_TURN_PREFIX
    start = time.perf_counter()
    tools = SLM_OPENAI_TOOLS if openai_tools is None else openai_tools
    prompt = format_qwen35_chat_prompt(messages, openai_tools=tools, enable_thinking=thinking)

    agent_prefix = get_agent_shared_prefix()
    uses_agent_prefix = bool(tools and prompt.startswith(agent_prefix))
    # Derive the base turn signature up to the first user message so multi-step Step 1 -> Step 2 stays in RAM
    user_end = prompt.find("<|im_end|>\n", len(agent_prefix)) if uses_agent_prefix else -1
    turn_prefix = prompt[: user_end + len("<|im_end|>\n")] if user_end > 0 else prompt

    effective_max_tokens = max(int(max_new_tokens), 1024) if thinking else int(max_new_tokens)
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "n_predict": effective_max_tokens,
        "cache_prompt": True,
        "id_slot": 0,
        "stop": QWEN35_STOPS,
        "stream": emit is not None,
        "temperature": 0.0,
        "repeat_penalty": 1.05,
        "repeat_last_n": 96,
        "dry_multiplier": 0.45,
        "dry_base": 1.75,
        "dry_allowed_length": 5,
        "dry_penalty_last_n": 256,
    }

    def _run_completion(body_dict: Dict[str, Any]) -> Tuple[str, int]:
        nonlocal start
        req = urllib.request.Request(
            f"{LLAMA_SERVER_URL}/completion",
            data=json.dumps(body_dict, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if emit is not None:
            pieces: List[str] = []
            n_tok_local = 0
            tim_local: Dict[str, Any] = {}
            demux = _Qwen35StreamDemux(emit, thinking=thinking)
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk_s = line[5:].strip()
                    if not chunk_s or chunk_s == "[DONE]":
                        continue
                    obj = json.loads(chunk_s)
                    delta = obj.get("content") or ""
                    if delta:
                        pieces.append(delta)
                        emit({"type": "token", "step": step_num, "delta": delta})
                        demux.feed(delta)
                        tail_joined = "".join(pieces[-48:])
                        _, looped = _strip_repetition_tail(tail_joined)
                        if looped:
                            _PERF_STATS["repetition_breaks"] = int(_PERF_STATS.get("repetition_breaks") or 0) + 1
                            try:
                                resp.close()
                            except Exception:
                                pass
                            break
                    if obj.get("stop"):
                        tim_local = obj.get("timings") or {}
                        n_tok_local = int(tim_local.get("predicted_n") or obj.get("tokens_predicted") or 0)
                        break
            demux.finish()
            _record_gguf_timings(tim_local, time.perf_counter() - start)
            txt = "".join(pieces).strip()
            txt, was_trimmed = _strip_repetition_tail(txt)
            if was_trimmed:
                txt = txt + " [REPETITION_ABORTED]"
            return txt, n_tok_local

        with urllib.request.urlopen(req, timeout=300) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        tim_local = res.get("timings") or {}
        _record_gguf_timings(tim_local, time.perf_counter() - start)
        txt = str(res.get("content") or "").strip()
        txt, was_trimmed = _strip_repetition_tail(txt)
        if was_trimmed:
            _PERF_STATS["repetition_breaks"] = int(_PERF_STATS.get("repetition_breaks") or 0) + 1
            txt = txt + " [REPETITION_ABORTED]"
        n_tok_local = int(tim_local.get("predicted_n") or res.get("tokens_predicted") or 0)
        return txt, n_tok_local

    with GEN_LOCK:
        # Restore the pre-warmed 5.7k-token system+tools DeltaNet state in <0.5s whenever prefix switches
        if _PERF_STATS.get("slot_save_ok") and uses_agent_prefix:
            same_turn_chain = bool(_LAST_SLOT_CONTAINS_AGENT_PREFIX and _LAST_TURN_PREFIX and prompt.startswith(_LAST_TURN_PREFIX))
            if not same_turn_chain:
                if _slot_action("restore", AGENT_PREFIX_SLOT_FILE) is not None:
                    _PERF_STATS["slot_restore_count"] = int(_PERF_STATS.get("slot_restore_count") or 0) + 1
        elif not uses_agent_prefix:
            _LAST_SLOT_CONTAINS_AGENT_PREFIX = False

        try:
            reply_text, n_tok = _run_completion(payload)
        except urllib.error.HTTPError as he:
            if he.code == 400:
                # Fallback cleanly without DRY sampler args if running on older llama-server build
                fallback_payload = {
                    k: v for k, v in payload.items()
                    if not k.startswith("dry_")
                }
                reply_text, n_tok = _run_completion(fallback_payload)
            else:
                raise

        _LAST_SLOT_CONTAINS_AGENT_PREFIX = uses_agent_prefix
        _LAST_TURN_PREFIX = turn_prefix if uses_agent_prefix else ""

    if thinking and reply_text and "<think>" not in reply_text and "</think>" in reply_text:
        reply_text = f"<think>\n{reply_text}"

    if not n_tok and reply_text:
        n_tok = max(1, len(reply_text) // 4)
    elapsed = time.perf_counter() - start
    return reply_text, n_tok, elapsed


def _generate_model_turn(
    messages: List[Dict[str, str]],
    max_new_tokens: int,
    thinking: bool,
    emit: Optional[Any] = None,
    step_num: int = 1,
    openai_tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, int, float]:
    """Run one deterministic LLM turn (CPU llama-server GGUF or GPU Transformers+PEFT)."""
    init_model()
    if USE_GGUF:
        return _generate_gguf_turn(
            messages, max_new_tokens, thinking, emit=emit, step_num=step_num, openai_tools=openai_tools
        )

    import torch
    from transformers import TextIteratorStreamer

    if IS_GEMMA4:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=thinking,
        ).to(model.device)
        input_len = inputs["input_ids"].shape[-1]
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if not thinking:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = 1.0
            gen_kwargs["top_p"] = 0.95
            gen_kwargs["top_k"] = 64
    else:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": False,
        }

    start = time.perf_counter()
    if emit is not None:
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs["streamer"] = streamer
        gen_err: List[Optional[Exception]] = [None]

        def _bg_generate():
            try:
                with GEN_LOCK:
                    with torch.no_grad():
                        model.generate(**inputs, **gen_kwargs)
            except Exception as exc:
                gen_err[0] = exc
                streamer.end()

        t = threading.Thread(target=_bg_generate, daemon=True)
        t.start()
        pieces: List[str] = []
        for delta in streamer:
            if delta:
                pieces.append(delta)
                emit({"type": "token", "step": step_num, "delta": delta})
        t.join()
        if gen_err[0] is not None:
            raise gen_err[0]
        elapsed = time.perf_counter() - start
        reply_text = "".join(pieces).strip()
        n_tok = len(tokenizer.encode(reply_text, add_special_tokens=False)) if reply_text else 0
        return reply_text, n_tok, elapsed

    with GEN_LOCK:
        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
    elapsed = time.perf_counter() - start
    gen_ids = out_ids[0][input_len:]

    if IS_GEMMA4:
        raw_gen = processor.decode(gen_ids, skip_special_tokens=False)
        reply_text = ""
        try:
            parsed = processor.parse_response(raw_gen)
        except Exception:
            parsed = None
        if isinstance(parsed, dict):
            thought = (parsed.get("thinking") or parsed.get("thought") or "").strip()
            content = (parsed.get("content") or parsed.get("text") or "").strip()
            reply_text = content or (f"<think>\n{thought}\n</think>" if thought else "")
        if not reply_text:
            reply_text = processor.decode(gen_ids, skip_special_tokens=True).strip()
    else:
        reply_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    return reply_text, int(gen_ids.shape[0]), elapsed
