"""SchGen orchestration handler.

Glues together three local services into a single OpenAI-compat response:

* :9362 — gpt-oss-20b BF16 + SchGen LoRA (Studio, MPS, ~3-5 min latency)
* :9410 — DSL executor sandbox (docker, sub-second)
* in-process — ``BM25SymbolSelector`` over ``data/schgen/organized_lib.json``

The handler is invoked from ``server.py`` at the top of ``chat_completions``
whenever ``req.model == "ailiance-schgen-kicad"``, short-circuiting the
classifier/cascade/FC machinery.

Response shape — OpenAI-compat, kicad_sch carried in ``choices[0].message.content``
as base64. Trace metadata (durations, code length, errors) is stamped onto
``ailiance`` (top-level extension field) so observability is preserved without
breaking SDKs that don't surface response headers.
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

# ---------------------------------------------------------------------------
# Config — env-overridable so the same code can target staging / dev.
# ---------------------------------------------------------------------------

SCHGEN_ALIAS = "ailiance-schgen-kicad"

SCHGEN_LLM_URL = os.environ.get(
    "SCHGEN_LLM_URL", "http://localhost:9362"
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

# Kept verbatim from the SchGen reference (modules/symbol_context.py) so that
# the LoRA-tuned LLM sees the exact distribution it was trained on.
_SCHGEN_SYSTEM = (
    "You are SchGen, a KiCad schematic generator. Given a natural-language "
    "circuit description and a curated symbol palette, emit Python DSL code "
    "(using the SchGen primitives `add_component`, `add_wire`, `add_label`, "
    "`add_power`) that materialises the schematic. Respond on the `final` "
    "channel with ONLY the Python code block — no prose, no commentary."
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
    body = m.group(1) if m else content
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
    }
    r = await http_client.post(
        f"{SCHGEN_LLM_URL}/v1/chat/completions",
        json=body,
        timeout=SCHGEN_TIMEOUT_S,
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
    max_tokens: int = 4096,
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

    raw_content = (
        llm_resp.get("choices", [{}])[0].get("message", {}).get("content", "")
    )
    usage = llm_resp.get("usage", {}) or {}
    dsl = _extract_dsl(raw_content)
    code_len = len(dsl)

    # --- Executor -------------------------------------------------------
    t0 = time.perf_counter()
    try:
        exec_resp = await _exec_call(http_client, dsl, schematic_name)
    except httpx.RequestError as exc:
        raise SchGenError(
            "exec_unreachable",
            f"Executor :9410 unreachable: {exc}",
            status_code=503,
        ) from exc
    exec_ms = round((time.perf_counter() - t0) * 1000, 1)
    kicad_sch_b64 = exec_resp.get("kicad_sch_b64", "")
    sch_bytes = (
        len(base64.b64decode(kicad_sch_b64)) if kicad_sch_b64 else 0
    )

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
                    "content": kicad_sch_b64,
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
