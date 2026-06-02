"""SchGen orchestration: BM25 symbol selection + LLM DSL synthesis + executor.

Sprint S4 (2026-06-02). Exposes ``ailiance-schgen-kicad`` on /v1/chat/completions:

  user prompt  ──►  BM25 top-30 symbols  ──►  Harmony chat  ──►  LLM :9362
                                                                       │
                                                                       ▼
                                                              Python DSL (final)
                                                                       │
                                                                       ▼
                                                              executor :9410
                                                                       │
                                                                       ▼
                                                              .kicad_sch (b64)

The handler is independent from the LLM runtime (transformers MPS today,
omlx tomorrow) — only ``SCHGEN_LLM_URL`` changes when the upstream moves.
"""
from __future__ import annotations

from .handler import (
    SCHGEN_ALIAS,
    SCHGEN_EXEC_URL,
    SCHGEN_LLM_URL,
    SchGenError,
    get_selector,
    handle_schgen_orchestration,
    probe_upstreams,
)

__all__ = [
    "SCHGEN_ALIAS",
    "SCHGEN_EXEC_URL",
    "SCHGEN_LLM_URL",
    "SchGenError",
    "get_selector",
    "handle_schgen_orchestration",
    "probe_upstreams",
]
