"""schgen-proxy: Harmony-stripping FastAPI proxy in front of mlx_lm.server.

Listens on :9362 (public), forwards to mlx_lm.server on 127.0.0.1:9363.
Post-processes /v1/chat/completions to extract `final` channel content
from Harmony format, dropping `analysis`/`commentary` segments.

Sprint #61 (2026-06-04): saves bandwidth across the autossh tunnel and
gives a clean DSL response even when the gateway is bypassed.
"""
from __future__ import annotations

import logging
import re

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

BACKEND = "http://127.0.0.1:9363"
MIN_MAX_TOKENS = 8192

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("schgen-proxy")

app = FastAPI(title="schgen-proxy", version="1.0.0")

# Match  <|channel|>analysis|commentary <|message|> ... <|channel|>final<|message|> CONTENT (<|end|>|<|return|>|EOS)
HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>(?:analysis|commentary)<\|message\|>.*?<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)
# Fallback: just a final channel with no preceding analysis
HARMONY_FINAL_ONLY_RE = re.compile(
    r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)


def _strip_harmony(content: str) -> tuple[str, bool]:
    if not content:
        return content, False
    m = HARMONY_FINAL_RE.search(content)
    if m:
        return m.group(1).strip(), True
    m = HARMONY_FINAL_ONLY_RE.search(content)
    if m:
        return m.group(1).strip(), True
    return content, False


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok", "backend": BACKEND}


@app.post("/v1/chat/completions")
async def chat(req: Request) -> Response:
    body = await req.json()
    body["max_tokens"] = max(int(body.get("max_tokens") or 0), MIN_MAX_TOKENS)
    # Streaming not yet stripped; force non-stream to keep semantics correct.
    if body.get("stream"):
        log.info("stream=True requested; downgrading to non-stream for harmony strip")
        body["stream"] = False
    async with httpx.AsyncClient(timeout=600.0) as client:
        r = await client.post(f"{BACKEND}/v1/chat/completions", json=body)
    if r.headers.get("content-type", "").startswith("application/json"):
        data = r.json()
        stripped_any = False
        for choice in data.get("choices", []):
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            stripped, was_stripped = _strip_harmony(content)
            if was_stripped:
                msg["content"] = stripped
                choice["message"] = msg
                choice["harmony_stripped"] = True
                stripped_any = True
        if stripped_any:
            data.setdefault("x_proxy", {})["harmony_stripped"] = True
            log.info("harmony stripped on %d choice(s)", sum(1 for c in data.get("choices", []) if c.get("harmony_stripped")))
        return JSONResponse(data, status_code=r.status_code)
    return Response(content=r.content, status_code=r.status_code, headers=dict(r.headers))


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def passthrough(path: str, req: Request) -> Response:
    body = await req.body()
    headers = {k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length")}
    async with httpx.AsyncClient(timeout=600.0) as client:
        r = await client.request(req.method, f"{BACKEND}/{path}", content=body, headers=headers, params=dict(req.query_params))
    resp_headers = {k: v for k, v in r.headers.items() if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")}
    return Response(content=r.content, status_code=r.status_code, headers=resp_headers, media_type=r.headers.get("content-type"))
