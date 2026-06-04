"""SchGen orchestration handler.

Glues together three local services into a single OpenAI-compat response:

* :9362 — gpt-oss-20b BF16 + SchGen LoRA (Studio, MPS, ~3-5 min latency)
* :9410 — DSL executor sandbox (docker, sub-second)
* in-process — ``BM25SymbolSelector`` over ``data/schgen/organized_lib.json``

The handler is invoked from ``server.py`` at the top of ``chat_completions``
whenever ``req.model == "ailiance-schgen-kicad"``, short-circuiting the
classifier/cascade/FC machinery.

Response shape — OpenAI-compat, kicad_sch raw S-expression text carried in
``choices[0].message.content`` (utf-8). The base64-encoded binary form remains
mirrored on ``extensions.ailiance.kicad_sch_b64`` for clients that prefer the
legacy binary-safe envelope. Trace metadata (durations, code length, errors)
is stamped onto ``ailiance`` (top-level extension field).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
import uuid
from pathlib import Path
from threading import Lock

import httpx
import structlog
from fastapi import HTTPException

log = structlog.get_logger("schgen")

from .dsl_fixup import fixup_dsl_lib_ids  # noqa: E402  (kept near logger init)

# ---------------------------------------------------------------------------
# Config — env-overridable so the same code can target staging / dev.
# ---------------------------------------------------------------------------

SCHGEN_ALIAS = "ailiance-schgen-kicad"

SCHGEN_LLM_URL = os.environ.get(
    "SCHGEN_LLM_URL", "http://localhost:9362"
)
SCHGEN_LLM_BACKUP_URL = os.environ.get(
    "SCHGEN_LLM_BACKUP_URL", ""
)
SCHGEN_LLM_BACKUP_MODEL = os.environ.get(
    "SCHGEN_LLM_BACKUP_MODEL", SCHGEN_LLM_MODEL if "SCHGEN_LLM_MODEL" in dir() else ""
)
SCHGEN_EXEC_URL = os.environ.get(
    "SCHGEN_EXEC_URL", "http://localhost:9410"
)
SCHGEN_LIB_PATH = Path(
    os.environ.get(
        "SCHGEN_LIB_PATH",
        "/home/electron/ailiance/data/schgen/organized_lib.json",
    )
)
SCHGEN_TOP_K = int(os.environ.get("SCHGEN_TOP_K", "30"))
SCHGEN_TIMEOUT_S = float(os.environ.get("SCHGEN_TIMEOUT_S", "600"))
SCHGEN_LLM_MODEL = os.environ.get("SCHGEN_LLM_MODEL", "ailiance-schgen-kicad")
# Sprint #64 (2026-06-04): on ``exec_bad_dsl`` (executor 4xx, AST/SyntaxError
# rejection) the LLM is re-called once with a small temperature bump to
# break out of the greedy trajectory that produced the bad syntax. Disable
# by setting ``SCHGEN_DSL_RETRY_ENABLED=0``.
SCHGEN_DSL_RETRY_ENABLED = os.environ.get(
    "SCHGEN_DSL_RETRY_ENABLED", "1"
) not in ("0", "false", "False", "")
SCHGEN_DSL_RETRY_TEMPERATURE = float(
    os.environ.get("SCHGEN_DSL_RETRY_TEMPERATURE", "0.2")
)
SCHGEN_TRACE_PATH = Path(
    os.environ.get(
        "SCHGEN_TRACE_PATH",
        "/home/electron/ailiance/audit/schgen-orchestration.jsonl",
    )
)

# ---------------------------------------------------------------------------
# BM25 singleton (lazy load on first request, ~1-2s startup).
# ---------------------------------------------------------------------------

_selector_lock = Lock()
_selector = None  # type: ignore[var-annotated]


def get_selector():
    """Return process-wide ``BM25SymbolSelector`` singleton."""
    global _selector
    if _selector is not None:
        return _selector
    with _selector_lock:
        if _selector is not None:
            return _selector
        from .bm25_selector import BM25SymbolSelector

        t0 = time.perf_counter()
        sel = BM25SymbolSelector(SCHGEN_LIB_PATH)
        log.info(
            "schgen.selector_loaded",
            backend=sel.backend,
            docs=len(sel),
            load_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        _selector = sel
        return _selector


# ---------------------------------------------------------------------------
# Harmony prompt construction.
# ---------------------------------------------------------------------------

# Adapted verbatim from the SchGen reference (SchGen/config.py
# prepare_context()) so that the LoRA-tuned LLM sees the exact distribution it
# was trained on. The primitives here are the REAL SchGen runtime API
# (vendored in the executor at modules/kicad_sch_interface.py).
#
# S4-bis fix (2026-06-02): earlier versions listed hallucinated primitives
# (`add_component`, `add_wire`, `add_power`) which sent the LLM into endless
# analysis-channel loops and produced zero valid DSL. The LoRA was trained
# against `add_schematic_symbol`, `connect_pins`, `add_label`,
# `write_out_all_wires`.
_SCHGEN_SYSTEM = (
    "You need to complete a user request by outputting executable Python code "
    "that generates a KiCad schematic file corresponding to the request. "
    "Generate the Python code to edit the schematic file using the KiCad "
    "Python API. YOU MUST MAKE SURE THE FINAL CODE ALIGNS WITH THE THINKING "
    "PROCESS.\n"
    "###\n"
    "You have the following functions available to you and can create new "
    "functions based on them:\n"
    "- def add_schematic_symbol(symbol_lib=\"RF_Module\", "
    "symbol_name=\"ESP-WROOM-02\", pos_x=150, pos_y=100, reference=\"U1\", "
    "value=\"\", rotation=0, mirror:str=None): Add any component symbol from "
    "a KiCad library into your schematic. symbol_lib and symbol_name specify "
    "the library and symbol name. pos_x/pos_y are in mm. reference is the "
    "unique identifier (e.g. \"U1\", \"R1\"). value is the component value "
    "(e.g. \"10K\", \"100nF\"). rotation is 0/90/180/270. mirror is \"X\", "
    "\"Y\", or None.\n"
    "NOTE: if no value is implied, pick a sensible default (\"10K\" for a "
    "pull-up, \"100nF\" for a decoupling cap). value must NOT contain "
    "spaces, parentheses, or \"TBD\".\n"
    "- def get_pin_location(symbol_ref: str, pin_name: str): Return (x, y) "
    "of a pin. For power symbols or labels, pin_name is \"1\".\n"
    "- def add_label(label_pos: list, label_text: str, label_ref: str, "
    "label_type: str = \"input\", text_orient: str = \"left\"): Add a label. "
    "label_pos is [x, y] in mm. label_type is \"input\", \"output\", or "
    "\"bidirectional\". text_orient is \"left\", \"right\", \"top\", "
    "\"bottom\".\n"
    "- def connect_pins(sym_a: str, pin_a: str, sym_b: str, pin_b: str): "
    "Create a connection between pin_a of sym_a and pin_b of sym_b. Labels "
    "are treated as symbols; for power symbols and labels, pin is \"1\".\n"
    "- def write_out_all_wires(): Write out all wires of connections in the "
    "schematic. Call this exactly once at the end.\n"
    "###\n"
    "Power symbols live in the \"power\" library: power:VCC, power:GND, "
    "power:+3V3, power:+5V, power:+1V8, etc.\n"
    "Resistors / capacitors / inductors live in the \"Device\" library: "
    "Device:R, Device:C, Device:L, Device:D, Device:LED.\n"
    "###\n"
    "Example — 10k pull-up on a single GPIO:\n"
    "```python\n"
    "import sys, os\n"
    "PROJECT_PATH = os.environ[\"PROJECT_PATH\"]\n"
    "sys.path.append(PROJECT_PATH)\n"
    "from modules.kicad_sch_interface import *\n"
    "\n"
    "add_schematic_symbol(symbol_lib=\"power\", symbol_name=\"+3V3\", "
    "pos_x=100.0, pos_y=80.0, reference=\"#PWR1\", value=\"+3V3\", "
    "rotation=0, mirror=\"None\")\n"
    "add_schematic_symbol(symbol_lib=\"Device\", symbol_name=\"R\", "
    "pos_x=100.0, pos_y=95.0, reference=\"R1\", value=\"10K\", rotation=0, "
    "mirror=\"None\")\n"
    "x_R1_2, y_R1_2 = get_pin_location(symbol_ref=\"R1\", pin_name=\"2\")\n"
    "add_label(label_pos=[x_R1_2+5, y_R1_2], label_text=\"GPIO0\", "
    "label_ref=\"GPIO0_0\", label_type=\"input\", text_orient=\"right\")\n"
    "connect_pins(\"#PWR1\", \"1\", \"R1\", \"1\")\n"
    "connect_pins(\"R1\", \"2\", \"GPIO0_0\", \"1\")\n"
    "write_out_all_wires()\n"
    "```\n"
    "###\n"
    "Respond on the `final` channel with ONLY the Python code block (fenced "
    "with ```python ... ```). No prose, no commentary, no analysis text in "
    "the final channel. Always begin with the import preamble shown above "
    "and always end with `write_out_all_wires()`."
)


def _describe_symbols(hits) -> str:
    lines = []
    for h in hits:
        desc = (h.description or "").strip().replace("\n", " ")
        if len(desc) > 120:
            desc = desc[:117] + "..."
        lines.append(f"- {h.lib_name}:{h.name}" + (f"  # {desc}" if desc else ""))
    return "\n".join(lines)


def _build_messages(user_prompt: str, hits) -> list[dict]:
    user = (
        f"Schematic request:\n{user_prompt.strip()}\n\n"
        f"Available symbols (top {len(hits)} from the KiCad libraries):\n"
        f"{_describe_symbols(hits)}\n\n"
        "Emit the Python DSL on the `final` channel."
    )
    return [
        {"role": "system", "content": _SCHGEN_SYSTEM},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Final-channel extraction.
# ---------------------------------------------------------------------------

_FINAL_RE = re.compile(
    r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)
_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def _pick_message_text(message: dict) -> tuple[str, bool]:
    """Return (text, used_reasoning_fallback) from an OpenAI-compat message.

    vLLM serving gpt-oss-20b intermittently puts the entire response into
    ``message.reasoning`` (or ``message.reasoning_content``) and leaves
    ``message.content`` null/empty. When that happens, fall back to the
    reasoning field so the DSL can still be extracted.

    The caller is expected to log a structured WARN when the bool is True
    so the rate of fallback can be monitored.
    """
    content = message.get("content") or ""
    if content.strip():
        return content, False
    for key in ("reasoning", "reasoning_content"):
        alt = message.get(key) or ""
        if isinstance(alt, str) and alt.strip():
            return alt, True
    return content, False


def _extract_dsl(content: str) -> str:
    """Pull the Python DSL out of the LLM response.

    Handles three shapes:
      * Harmony-formatted: ``<|channel|>final<|message|>...<|end|>``
      * Markdown-fenced:  ` ```python\n...\n``` `
      * Bare code (degenerate fallback)
    """
    if not content:
        raise SchGenError(
            "llm_empty_response",
            "LLM returned no content",
            status_code=502,
        )
    m = _FINAL_RE.search(content)
    if m:
        body = m.group(1)
    else:
        # No Harmony final channel. Accept ONLY if the raw content is itself a
        # fenced python block — otherwise the LLM likely got stuck in
        # analysis-channel thinking and never finalized. Surfacing that as a
        # dedicated error is far more useful than letting the executor reject
        # arbitrary natural-language text with a U+25B2 AST syntax error.
        if "<|channel|>" in content and "<|channel|>final" not in content:
            raise SchGenError(
                "llm_no_final_channel",
                "LLM emitted non-final channels (analysis/commentary) but "
                "never reached the `final` channel — likely a thinking loop "
                "or truncated generation. Increase max_tokens or refine the "
                "system prompt.",
                status_code=502,
            )
        body = content
    fence = _FENCE_RE.search(body)
    if fence:
        body = fence.group(1)
    body = body.strip()
    if not body:
        raise SchGenError(
            "llm_empty_dsl",
            "LLM final channel was empty",
            status_code=502,
        )
    return body


# ---------------------------------------------------------------------------
# Errors.
# ---------------------------------------------------------------------------


class SchGenError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 500):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Trace JSONL — fire-and-forget so client latency is untouched.
# ---------------------------------------------------------------------------

_trace_lock = Lock()


def _emit_trace(event: dict) -> None:
    try:
        SCHGEN_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False, default=str)
        with _trace_lock:
            with SCHGEN_TRACE_PATH.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception as exc:  # noqa: BLE001
        log.warning("schgen.trace_failed", error=str(exc))


# ---------------------------------------------------------------------------
# Orchestration.
# ---------------------------------------------------------------------------


async def _llm_call(
    http_client: httpx.AsyncClient,
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float,
) -> dict:
    body = {
        "model": SCHGEN_LLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        # gpt-oss-20b on vLLM intermittently dumps the full DSL into
        # `message.reasoning` instead of `message.content` when reasoning
        # mode is left on default ("medium"). Forcing "low" reduces the
        # probability of that split; the fallback in
        # `_pick_message_text` below catches the residual cases.
        "reasoning_effort": "low",
    }
    async def _try(url: str, model: str | None) -> httpx.Response:
        local_body = dict(body)
        if model:
            local_body["model"] = model
        return await http_client.post(
            f"{url}/v1/chat/completions",
            json=local_body,
            timeout=SCHGEN_TIMEOUT_S,
        )

    primary_err: Exception | None = None
    r = None
    try:
        r = await _try(SCHGEN_LLM_URL, None)
        if r.status_code >= 500:
            primary_err = SchGenError(
                "llm_upstream_error",
                f"LLM primary {SCHGEN_LLM_URL} returned {r.status_code}: {r.text[:200]}",
                status_code=502,
            )
            r = None
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
        primary_err = exc
        r = None

    if r is None and SCHGEN_LLM_BACKUP_URL:
        log.warning("schgen.failover", primary=SCHGEN_LLM_URL, backup=SCHGEN_LLM_BACKUP_URL, error=str(primary_err))
        backup_model = SCHGEN_LLM_BACKUP_MODEL or None
        r = await _try(SCHGEN_LLM_BACKUP_URL, backup_model)
        if r.status_code >= 500:
            raise SchGenError(
                "llm_upstream_error",
                f"LLM backup {SCHGEN_LLM_BACKUP_URL} returned {r.status_code}: {r.text[:200]}",
                status_code=502,
            )

    if r is None:
        if isinstance(primary_err, SchGenError):
            raise primary_err
        raise SchGenError(
            "llm_upstream_error",
            f"LLM primary {SCHGEN_LLM_URL} unreachable and no backup configured: {primary_err}",
            status_code=502,
        )

    if r.status_code >= 500:
        raise SchGenError(
            "llm_upstream_error",
            f"LLM :9362 returned {r.status_code}: {r.text[:200]}",
            status_code=502,
        )
    if r.status_code >= 400:
        raise SchGenError(
            "llm_bad_request",
            f"LLM :9362 returned {r.status_code}: {r.text[:200]}",
            status_code=502,
        )
    return r.json()


async def _exec_call(
    http_client: httpx.AsyncClient, dsl: str, schematic_name: str
) -> dict:
    body = {"dsl_python": dsl, "schematic_name": schematic_name}
    r = await http_client.post(
        f"{SCHGEN_EXEC_URL}/execute",
        json=body,
        timeout=60.0,
    )
    if r.status_code >= 500:
        raise SchGenError(
            "exec_upstream_error",
            f"Executor :9410 returned {r.status_code}: {r.text[:300]}",
            status_code=503,
        )
    if r.status_code >= 400:
        raise SchGenError(
            "exec_bad_dsl",
            f"Executor rejected DSL ({r.status_code}): {r.text[:300]}",
            status_code=422,
        )
    return r.json()


async def handle_schgen_orchestration(
    *,
    user_prompt: str,
    http_client: httpx.AsyncClient,
    max_tokens: int = 8192,
    temperature: float = 0.2,
    schematic_name: str | None = None,
) -> dict:
    """Run the full BM25 → LLM → executor pipeline. Returns OpenAI-compat dict.

    Raises ``SchGenError`` on any stage failure — the caller maps that to
    HTTPException with the right status code.
    """
    t_start = time.perf_counter()
    req_id = uuid.uuid4().hex[:16]
    schematic_name = schematic_name or f"schgen_{req_id}"

    # --- BM25 -----------------------------------------------------------
    t0 = time.perf_counter()
    try:
        selector = await asyncio.to_thread(get_selector)
        hits = await asyncio.to_thread(selector.select, user_prompt, SCHGEN_TOP_K)
    except FileNotFoundError as exc:
        raise SchGenError(
            "selector_missing",
            f"organized_lib.json not found: {exc}",
            status_code=500,
        ) from exc
    select_ms = round((time.perf_counter() - t0) * 1000, 1)

    # --- LLM ------------------------------------------------------------
    messages = _build_messages(user_prompt, hits)
    t0 = time.perf_counter()
    try:
        llm_resp = await _llm_call(
            http_client, messages,
            max_tokens=max_tokens, temperature=temperature,
        )
    except httpx.RequestError as exc:
        raise SchGenError(
            "llm_unreachable",
            f"LLM :9362 unreachable: {exc}",
            status_code=502,
        ) from exc
    except asyncio.TimeoutError as exc:
        raise SchGenError(
            "llm_timeout",
            f"LLM :9362 timeout after {SCHGEN_TIMEOUT_S}s",
            status_code=504,
        ) from exc
    llm_ms = round((time.perf_counter() - t0) * 1000, 1)

    choice0 = llm_resp.get("choices", [{}])[0] or {}
    finish_reason = choice0.get("finish_reason") or ""
    message = choice0.get("message", {}) or {}
    raw_content, reasoning_field_fallback = _pick_message_text(message)
    if finish_reason == "length":
        # vLLM hit max_tokens — the DSL is almost certainly truncated mid-call
        # (unterminated string / unmatched bracket) and will fail executor
        # syntax check. Surface a dedicated error rather than letting the
        # executor return a confusing "closing parenthesis ']' does not match"
        # message that masks the real cause.
        log.warning(
            "schgen.llm_truncated",
            req_id=req_id,
            max_tokens=max_tokens,
            completion_tokens=(llm_resp.get("usage") or {}).get(
                "completion_tokens"
            ),
        )
        raise SchGenError(
            "llm_truncated",
            f"LLM hit max_tokens={max_tokens} before completing the DSL "
            "(finish_reason=length). Retry with a larger max_tokens "
            "(the model context window is 16384 tokens; the prompt uses "
            "~2500 leaving ~13000 for generation).",
            status_code=502,
        )
    if reasoning_field_fallback:
        log.warning(
            "schgen.reasoning_field_fallback",
            req_id=req_id,
            reasoning_field_fallback=True,
            content_len=len(message.get("content") or ""),
            reasoning_len=len(raw_content),
        )
    usage = llm_resp.get("usage", {}) or {}
    dsl = _extract_dsl(raw_content)
    # Sprint #65: fuzzy-fix lib_ids the LoRA stripped (e.g. MCP23017 ->
    # MCP23017x-x-SO) against the BM25 candidate set we just retrieved.
    bm25_lib_ids_main = [f"{h.lib_name}:{h.name}" for h in hits]
    dsl, dsl_fixups = fixup_dsl_lib_ids(dsl, bm25_lib_ids_main, logger=log)
    code_len = len(dsl)

    # --- Executor -------------------------------------------------------
    # Sprint #64: on ``exec_bad_dsl`` (executor rejects DSL on AST/Syntax
    # error) re-call the LLM once with ``temperature=0.2`` plus a hint
    # carrying the previous syntax error, then re-run the executor. The
    # original error is preserved if the retry also fails.
    t0 = time.perf_counter()
    dsl_retried = False
    retry_initial_error: str | None = None
    try:
        exec_resp = await _exec_call(http_client, dsl, schematic_name)
    except httpx.RequestError as exc:
        raise SchGenError(
            "exec_unreachable",
            f"Executor :9410 unreachable: {exc}",
            status_code=503,
        ) from exc
    except SchGenError as exc:
        if (
            not SCHGEN_DSL_RETRY_ENABLED
            or exc.code != "exec_bad_dsl"
        ):
            raise
        retry_initial_error = exc.message
        log.warning(
            "schgen.dsl_retry",
            req_id=req_id,
            initial_code="exec_bad_dsl",
            initial_status=422,
            retry_temperature=SCHGEN_DSL_RETRY_TEMPERATURE,
            dsl_len=code_len,
        )
        hint = (
            "Your previous attempt produced DSL that failed the "
            "executor's AST/syntax validation. The validator returned:\n"
            f"{retry_initial_error[:400]}\n"
            "Re-emit ONLY a valid python fenced block. Pay close "
            "attention to balanced brackets, no bare-number literals "
            "outside of function args, and complete string literals."
        )
        retry_messages = list(messages) + [
            {"role": "assistant", "content": raw_content},
            {"role": "user", "content": hint},
        ]
        try:
            retry_llm_resp = await _llm_call(
                http_client, retry_messages,
                max_tokens=max_tokens,
                temperature=SCHGEN_DSL_RETRY_TEMPERATURE,
            )
        except (httpx.RequestError, asyncio.TimeoutError) as inner:
            log.warning(
                "schgen.dsl_retry_llm_failed",
                req_id=req_id,
                error=str(inner),
            )
            raise exc from inner
        retry_choice0 = retry_llm_resp.get("choices", [{}])[0] or {}
        retry_message = retry_choice0.get("message", {}) or {}
        retry_raw, _ = _pick_message_text(retry_message)
        try:
            retry_dsl = _extract_dsl(retry_raw)
            retry_dsl, retry_fixups = fixup_dsl_lib_ids(
                retry_dsl, bm25_lib_ids_main, logger=log
            )
            if retry_fixups:
                dsl_fixups = (dsl_fixups or []) + retry_fixups
        except SchGenError as extract_err:
            log.warning(
                "schgen.dsl_retry_extract_failed",
                req_id=req_id,
                error=extract_err.code,
            )
            raise exc from extract_err
        try:
            exec_resp = await _exec_call(
                http_client, retry_dsl, schematic_name
            )
        except SchGenError as inner_exc:
            log.warning(
                "schgen.dsl_retry_failed",
                req_id=req_id,
                final_code=inner_exc.code,
                initial_code="exec_bad_dsl",
            )
            raise exc from inner_exc
        log.info(
            "schgen.dsl_retry_success",
            req_id=req_id,
            initial_code="exec_bad_dsl",
            final_code="ok",
            retry_temperature=SCHGEN_DSL_RETRY_TEMPERATURE,
        )
        dsl_retried = True
        dsl = retry_dsl
        code_len = len(dsl)
        retry_usage = retry_llm_resp.get("usage", {}) or {}
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[k] = (usage.get(k) or 0) + (retry_usage.get(k) or 0)
    exec_ms = round((time.perf_counter() - t0) * 1000, 1)
    kicad_sch_b64 = exec_resp.get("kicad_sch_b64", "")
    if kicad_sch_b64:
        sch_raw_bytes = base64.b64decode(kicad_sch_b64)
        sch_bytes = len(sch_raw_bytes)
        try:
            kicad_sch_text = sch_raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            # `.kicad_sch` is always utf-8 — defensive fallback only.
            kicad_sch_text = sch_raw_bytes.decode("utf-8", errors="replace")
    else:
        sch_bytes = 0
        kicad_sch_text = ""

    total_ms = round((time.perf_counter() - t_start) * 1000, 1)

    trace = {
        "ts": time.time(),
        "req_id": req_id,
        "schematic_name": schematic_name,
        "user_prompt_len": len(user_prompt),
        "schgen_select_ms": select_ms,
        "schgen_llm_ms": llm_ms,
        "schgen_exec_ms": exec_ms,
        "schgen_total_ms": total_ms,
        "n_symbols": len(hits),
        "code_len_chars": code_len,
        "kicad_sch_bytes": sch_bytes,
        "llm_usage": usage,
        "dsl_retried": dsl_retried,
        "dsl_lib_id_fixups": dsl_fixups,
    }
    _emit_trace(trace)
    log.info("schgen.success", **trace)

    response_id = f"chatcmpl-schgen-{req_id}"
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": SCHGEN_ALIAS,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": kicad_sch_text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
        "ailiance": {
            "alias": SCHGEN_ALIAS,
            "base_model": "gpt-oss-20b-BF16",
            "lora": ["schgen-kicad"],
            "schematic_name": schematic_name,
            "kicad_sch_b64": kicad_sch_b64,
            "kicad_sch_bytes": sch_bytes,
            "dsl_python": dsl,
            "selected_symbols": [
                {"lib_name": h.lib_name, "name": h.name, "score": h.score}
                for h in hits
            ],
            "trace": {
                "schgen_select_ms": select_ms,
                "schgen_llm_ms": llm_ms,
                "schgen_exec_ms": exec_ms,
                "schgen_total_ms": total_ms,
                "req_id": req_id,
                "dsl_retried": dsl_retried,
            },
        },
    }


# ---------------------------------------------------------------------------
# Health probe — called at app startup for early warning.
# ---------------------------------------------------------------------------


async def probe_upstreams(http_client: httpx.AsyncClient) -> dict:
    """Quick sanity check on LLM + executor. Logs warnings, never raises."""
    out: dict[str, str] = {}
    try:
        r = await http_client.get(
            f"{SCHGEN_LLM_URL}/v1/models", timeout=5.0
        )
        out["llm"] = f"http_{r.status_code}"
        if r.status_code != 200:
            log.warning("schgen.llm_health_degraded", status=r.status_code)
    except Exception as exc:  # noqa: BLE001
        out["llm"] = f"error:{exc.__class__.__name__}"
        log.warning("schgen.llm_unreachable", error=str(exc))
    try:
        r = await http_client.post(
            f"{SCHGEN_EXEC_URL}/execute", json={}, timeout=5.0
        )
        # Executor returns 422 on empty body — that's a healthy signal.
        out["executor"] = f"http_{r.status_code}"
        if r.status_code not in (200, 422):
            log.warning("schgen.exec_health_degraded", status=r.status_code)
    except Exception as exc:  # noqa: BLE001
        out["executor"] = f"error:{exc.__class__.__name__}"
        log.warning("schgen.exec_unreachable", error=str(exc))
    return out
