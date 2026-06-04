"""Tests for the SchGen orchestration handler (Sprint S4).

Covers the in-process orchestration path: BM25 selection (real selector
over a tiny stub library) + LLM mock + executor mock, asserting that
the gateway returns an OpenAI-compat envelope with the .kicad_sch
payload, that traces are populated, and that upstream errors map to
the right HTTP status.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from src.gateway import schgen as schgen_mod
from src.gateway.schgen import (
    SCHGEN_ALIAS,
    SchGenError,
    handle_schgen_orchestration,
)
from src.gateway.schgen.handler import (
    _build_messages,
    _extract_dsl,
    _pick_message_text,
)


# ---------------------------------------------------------------------------
# Tiny in-memory stub library so the selector load is sub-millisecond
# in CI and tests are hermetic.
# ---------------------------------------------------------------------------

_STUB_LIB = {
    "Device": [
        {"name": "R", "description": "Resistor", "keywords": "R resistor"},
        {"name": "C", "description": "Capacitor", "keywords": "C cap"},
        {"name": "L", "description": "Inductor", "keywords": "L coil"},
        {"name": "D", "description": "Diode", "keywords": "D diode"},
        {"name": "LED", "description": "Light-emitting diode", "keywords": "LED"},
    ],
    "power": [
        {"name": "GND", "description": "Ground", "keywords": "GND ground"},
        {"name": "+3V3", "description": "+3.3V rail", "keywords": "3v3"},
        {"name": "+5V", "description": "+5V rail", "keywords": "5v"},
        {"name": "VCC", "description": "VCC rail", "keywords": "vcc"},
        {"name": "VDD", "description": "VDD rail", "keywords": "vdd"},
        {"name": "VAA", "description": "VAA rail", "keywords": "vaa"},
        {"name": "PWR_FLAG", "description": "Power flag", "keywords": "flag"},
    ],
    "Connector_Generic": [
        {"name": f"Conn_01x0{i}", "description": f"Header 1x{i}", "keywords": "header"}
        for i in (1, 2, 3, 4, 5, 6, 8)
    ] + [
        {"name": "Conn_02x05_Odd_Even", "description": "2x5 header", "keywords": "header"}
    ],
    "Switch": [
        {"name": "SW_SPST", "description": "SPST switch", "keywords": "switch"},
        {"name": "SW_Push", "description": "Push button", "keywords": "switch button"},
    ],
    "MCU_ST_STM32F4": [
        {"name": "STM32F407VG", "description": "STM32F4 Cortex-M4", "keywords": "stm32 mcu"},
        # STM32F411xE has a trailing letter suffix on the digits — the
        # canonical case the BM25 prefix-boost has to recover.
        {"name": "STM32F411xE", "description": "STM32F4 Cortex-M4 100MHz, 512K Flash, LQFP", "keywords": "stm32 mcu"},
    ],
    "Interface_Expansion": [
        # MCP23017x-x-SO ships with the suffix glued to the part-number;
        # without the prefix-boost a query for "MCP23017" never reaches it.
        {"name": "MCP23017x-x-SO", "description": "16-bit IO expander, I2C, interrupts, SOIC-28", "keywords": "Microchip port-expander GPIO"},
        # PCA9555D has rich I2C keywords; BM25 alone ranks it first.
        {"name": "PCA9555D", "description": "IO expander 16 GPIO, I2C 400kHz", "keywords": "I2C TWI IO expander"},
    ],
}


@pytest.fixture(autouse=True)
def reset_selector_singleton(tmp_path, monkeypatch):
    """Point the selector at a stub lib and reset the process-wide singleton."""
    stub_path = tmp_path / "organized_lib.json"
    stub_path.write_text(json.dumps(_STUB_LIB), encoding="utf-8")
    monkeypatch.setattr(schgen_mod.handler, "SCHGEN_LIB_PATH", stub_path)
    monkeypatch.setattr(schgen_mod.handler, "SCHGEN_TRACE_PATH", tmp_path / "trace.jsonl")
    schgen_mod.handler._selector = None
    yield
    schgen_mod.handler._selector = None


# ---------------------------------------------------------------------------
# Unit tests on the small helpers.
# ---------------------------------------------------------------------------


def test_extract_dsl_strips_harmony_fences():
    raw = "<|channel|>analysis<|message|>think...<|channel|>final<|message|>```python\nfrom modules import *\nadd_power(name='VCC')\n```<|end|>"
    out = _extract_dsl(raw)
    assert "add_power" in out
    assert "```" not in out
    assert "<|" not in out


def test_extract_dsl_bare_code():
    raw = "from modules import *\nadd_component('Device', 'R', 'R1')"
    out = _extract_dsl(raw)
    assert "add_component" in out


def test_extract_dsl_empty_raises():
    with pytest.raises(SchGenError) as exc:
        _extract_dsl("")
    assert exc.value.code == "llm_empty_response"


def test_pick_message_text_prefers_content():
    msg = {"content": "hello", "reasoning": "ignored"}
    text, used_fallback = _pick_message_text(msg)
    assert text == "hello"
    assert used_fallback is False


def test_pick_message_text_falls_back_to_reasoning_when_content_null():
    # vLLM gpt-oss-20b intermittent bug: full DSL ends up in `reasoning`
    # and `content` is null/empty.
    msg = {
        "content": None,
        "reasoning": (
            "from modules.kicad_sch_interface import *\n"
            "add_schematic_symbol('Device', 'R', 'R1')\n"
        ),
    }
    text, used_fallback = _pick_message_text(msg)
    assert used_fallback is True
    assert "add_schematic_symbol" in text


def test_pick_message_text_falls_back_on_empty_string_content():
    msg = {"content": "   ", "reasoning_content": "from modules import *"}
    text, used_fallback = _pick_message_text(msg)
    assert used_fallback is True
    assert text == "from modules import *"


def test_pick_message_text_no_text_anywhere():
    text, used_fallback = _pick_message_text({"content": "", "reasoning": ""})
    assert text == ""
    assert used_fallback is False


def test_extract_dsl_from_reasoning_fallback_yields_dsl():
    """End-to-end: reasoning-field payload routed through _extract_dsl."""
    msg = {
        "content": None,
        "reasoning": (
            "from modules.kicad_sch_interface import add_schematic_symbol\n"
            "add_schematic_symbol('Device', 'R', 'R1')\n"
        ),
    }
    raw, used_fallback = _pick_message_text(msg)
    assert used_fallback
    dsl = _extract_dsl(raw)
    assert "add_schematic_symbol" in dsl
    assert dsl.startswith("from modules.kicad_sch_interface")


def test_build_messages_contains_symbols():
    sel = schgen_mod.get_selector()
    hits = sel.select("10K pullup", top_k=10)
    msgs = _build_messages("10K pullup between VCC and SDA", hits)
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "VCC" in msgs[1]["content"]
    assert "Device:R" in msgs[1]["content"]


def test_select_part_number_prefix_boost_recovers_mcp23017():
    """Sprint S6 (2026-06-04, RAG hits) — when the user asks for a specific
    part-number (``MCP23017``), the corresponding symbol must reach the
    user prompt even though KiCad's library names it ``MCP23017x-x-SO``
    (extra suffix letter glued to the digits). Without the prefix boost
    BM25 picks ``PCA9555D`` (richer I2C keywords) and the LLM hallucinates
    a ``MCU:MCP23017`` lib_id that the executor rejects.
    """
    sel = schgen_mod.get_selector()
    hits = sel.select("Add an MCP23017 I2C IO expander", top_k=10)
    names = [f"{h.lib_name}:{h.name}" for h in hits]
    assert "Interface_Expansion:MCP23017x-x-SO" in names, (
        f"MCP23017 prefix-boost missing — got: {names}"
    )
    msgs = _build_messages("Add an MCP23017 I2C IO expander", hits)
    assert "Interface_Expansion:MCP23017x-x-SO" in msgs[1]["content"]


def test_select_part_number_prefix_boost_recovers_stm32f411():
    """Same regression as MCP23017 for ``STM32F411`` → ``STM32F411xE``."""
    sel = schgen_mod.get_selector()
    hits = sel.select("STM32F411 minimal board with crystal", top_k=10)
    names = [f"{h.lib_name}:{h.name}" for h in hits]
    assert "MCU_ST_STM32F4:STM32F411xE" in names, (
        f"STM32F411 prefix-boost missing — got: {names}"
    )


def test_select_no_part_number_no_boost_no_regression():
    """Queries without a part-number-shaped token should rank exactly as
    plain BM25 — verifies the boost is a strict additive extension,
    not a behavioural change for the existing R/C/L/connector path.
    """
    sel = schgen_mod.get_selector()
    hits = sel.select("LED with a resistor", top_k=10)
    names = {f"{h.lib_name}:{h.name}" for h in hits}
    # The basic Device primitives must still dominate.
    assert "Device:LED" in names
    assert "Device:R" in names


# ---------------------------------------------------------------------------
# Orchestration: mocked LLM + executor.
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload

    @property
    def text(self) -> str:
        if isinstance(self._payload, str):
            return self._payload
        return json.dumps(self._payload)

    def json(self):
        return self._payload


class _FakeAsyncClient:
    def __init__(self, llm_response=None, exec_response=None, llm_status=200, exec_status=200, llm_exc=None, exec_exc=None):
        self._llm = llm_response or {
            "choices": [{"message": {"content": "<|channel|>final<|message|>```python\nfrom modules import *\nadd_component('Device', 'R', 'R1')\n```<|end|>"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        }
        self._exec = exec_response or {"kicad_sch_b64": base64.b64encode(b"(kicad_sch (version 20231120))").decode()}
        self._llm_status = llm_status
        self._exec_status = exec_status
        self._llm_exc = llm_exc
        self._exec_exc = exec_exc
        self.calls: list[tuple[str, dict]] = []

    async def post(self, url, json=None, timeout=None):  # noqa: A002
        self.calls.append((url, json))
        if "9362" in url:
            if self._llm_exc:
                raise self._llm_exc
            return _FakeResponse(self._llm_status, self._llm)
        if "9410" in url:
            if self._exec_exc:
                raise self._exec_exc
            return _FakeResponse(self._exec_status, self._exec)
        raise AssertionError(f"unexpected URL {url}")


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro) if False else asyncio.run(coro)


def test_orchestration_happy_path():
    client = _FakeAsyncClient()
    out = _run(handle_schgen_orchestration(
        user_prompt="10K pullup R1 between VCC and SDA",
        http_client=client,
    ))
    assert out["model"] == SCHGEN_ALIAS
    assert out["object"] == "chat.completion"
    assert out["choices"][0]["message"]["role"] == "assistant"
    # S5-fix: content is raw utf-8 .kicad_sch text (no b64 envelope).
    sch = out["choices"][0]["message"]["content"]
    assert isinstance(sch, str)
    assert sch.startswith("(kicad_sch")
    a = out["ailiance"]
    assert a["alias"] == SCHGEN_ALIAS
    assert a["base_model"] == "gpt-oss-20b-BF16"
    assert a["lora"] == ["schgen-kicad"]
    assert a["kicad_sch_bytes"] > 0
    # Legacy b64 envelope is still mirrored on the extension for binary-safe clients.
    assert a["kicad_sch_b64"]
    assert base64.b64decode(a["kicad_sch_b64"]).decode("utf-8") == sch
    assert a["dsl_python"].startswith("from modules import *")
    assert len(a["selected_symbols"]) > 0
    t = a["trace"]
    for k in ("schgen_select_ms", "schgen_llm_ms", "schgen_exec_ms", "schgen_total_ms"):
        assert k in t and t[k] >= 0
    # The mocked client got both calls in the right order.
    assert "9362" in client.calls[0][0]
    assert "9410" in client.calls[1][0]
    assert client.calls[1][1]["dsl_python"].startswith("from modules import *")


def test_orchestration_llm_5xx_maps_to_502():
    client = _FakeAsyncClient(llm_status=500, llm_response="boom")
    with pytest.raises(SchGenError) as exc:
        _run(handle_schgen_orchestration(user_prompt="hello", http_client=client))
    assert exc.value.status_code == 502
    assert exc.value.code == "llm_upstream_error"


def test_orchestration_llm_unreachable_maps_to_502():
    client = _FakeAsyncClient(llm_exc=httpx.ConnectError("refused"))
    with pytest.raises(SchGenError) as exc:
        _run(handle_schgen_orchestration(user_prompt="hello", http_client=client))
    assert exc.value.status_code == 502
    assert exc.value.code == "llm_unreachable"


def test_orchestration_exec_4xx_maps_to_422():
    client = _FakeAsyncClient(exec_status=400, exec_response={"detail": "bad dsl"})
    with pytest.raises(SchGenError) as exc:
        _run(handle_schgen_orchestration(user_prompt="hello", http_client=client))
    assert exc.value.status_code == 422
    assert exc.value.code == "exec_bad_dsl"


def test_orchestration_exec_unreachable_maps_to_503():
    client = _FakeAsyncClient(exec_exc=httpx.ConnectError("refused"))
    with pytest.raises(SchGenError) as exc:
        _run(handle_schgen_orchestration(user_prompt="hello", http_client=client))
    assert exc.value.status_code == 503
    assert exc.value.code == "exec_unreachable"


def test_orchestration_sends_reasoning_effort_low():
    """Each LLM POST must carry `reasoning_effort=low` to reduce the
    rate of vLLM gpt-oss-20b dumping the DSL into `reasoning`."""
    client = _FakeAsyncClient()
    _run(handle_schgen_orchestration(user_prompt="hello", http_client=client))
    llm_call = next(c for c in client.calls if "9362" in c[0])
    assert llm_call[1].get("reasoning_effort") == "low"


def test_orchestration_recovers_when_dsl_only_in_reasoning_field():
    """vLLM intermittent bug: content=null but reasoning carries the full DSL.
    The handler must transparently extract the DSL and complete the request."""
    llm_payload = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "reasoning": (
                        "<|channel|>final<|message|>```python\n"
                        "from modules.kicad_sch_interface import *\n"
                        "add_schematic_symbol('Device', 'R', 'R1')\n"
                        "```<|end|>"
                    ),
                }
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }
    client = _FakeAsyncClient(llm_response=llm_payload)
    out = _run(handle_schgen_orchestration(
        user_prompt="10K pullup R1 between VCC and SDA",
        http_client=client,
    ))
    # Pipeline must complete end-to-end despite the empty content field.
    assert out["choices"][0]["message"]["content"].startswith("(kicad_sch")
    assert out["ailiance"]["dsl_python"].startswith(
        "from modules.kicad_sch_interface"
    )


def test_orchestration_surfaces_llm_truncated_on_finish_reason_length():
    """When vLLM returns finish_reason=length, the handler must raise
    ``llm_truncated`` (502) rather than passing a half-written DSL to the
    executor which would then surface a confusing syntax error."""
    llm_payload = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "content": (
                        "```python\n"
                        "from modules.kicad_sch_interface import *\n"
                        "connect_pins(\"#PWR_"
                    ),
                },
            }
        ],
        "usage": {
            "prompt_tokens": 2500,
            "completion_tokens": 4096,
            "total_tokens": 6596,
        },
    }
    client = _FakeAsyncClient(llm_response=llm_payload)
    with pytest.raises(schgen_mod.handler.SchGenError) as exc:
        _run(handle_schgen_orchestration(
            user_prompt="big STM32F103 decoupling",
            http_client=client,
        ))
    assert exc.value.code == "llm_truncated"
    assert exc.value.status_code == 502


def test_orchestration_writes_trace_jsonl():
    client = _FakeAsyncClient()
    _run(handle_schgen_orchestration(user_prompt="capacitor 0.1uF", http_client=client))
    trace_path = schgen_mod.handler.SCHGEN_TRACE_PATH
    assert trace_path.exists()
    line = trace_path.read_text().strip().splitlines()[-1]
    event = json.loads(line)
    assert event["schematic_name"].startswith("schgen_")
    assert event["n_symbols"] > 0
    assert event["code_len_chars"] > 0


# ---------------------------------------------------------------------------
# Integration with the alias surface.
# ---------------------------------------------------------------------------


def test_schgen_alias_listed_in_public_aliases():
    from src.gateway.server import ALL_PUBLIC_ALIASES, _SCHGEN_ALIASES

    assert SCHGEN_ALIAS in _SCHGEN_ALIASES
    assert SCHGEN_ALIAS in ALL_PUBLIC_ALIASES


def test_schgen_alias_has_inventory_entry():
    from src.gateway.alias_inventory import inventory_or_unknown

    inv = inventory_or_unknown(SCHGEN_ALIAS)
    assert inv.alias == SCHGEN_ALIAS
    assert "schgen-kicad" in inv.lora
    assert "gpt-oss" in inv.base_model.lower()



# ---------------------------------------------------------------------------
# Sprint #64 — DSL syntax retry on ``exec_bad_dsl``.
# ---------------------------------------------------------------------------


class _SeqAsyncClient:
    """``_FakeAsyncClient`` variant that returns a sequence of LLM and
    executor responses, so we can simulate the retry path."""

    def __init__(self, llm_seq, exec_seq):
        # Each item is (status, payload).
        self._llm_seq = list(llm_seq)
        self._exec_seq = list(exec_seq)
        self.calls: list[tuple[str, dict]] = []
        self.llm_temperatures: list[float] = []

    async def post(self, url, json=None, timeout=None):  # noqa: A002
        self.calls.append((url, json))
        if "9362" in url:
            self.llm_temperatures.append(json.get("temperature"))
            status, payload = self._llm_seq.pop(0)
            return _FakeResponse(status, payload)
        if "9410" in url:
            status, payload = self._exec_seq.pop(0)
            return _FakeResponse(status, payload)
        raise AssertionError(f"unexpected URL {url}")


def _llm_payload(dsl_body: str) -> dict:
    return {
        "choices": [
            {
                "message": {
                    "content": (
                        "<|channel|>final<|message|>```python\n"
                        f"{dsl_body}\n"
                        "```<|end|>"
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }


def _exec_ok_payload() -> dict:
    return {"kicad_sch_b64": base64.b64encode(b"(kicad_sch (version 20231120))").decode()}


def test_dsl_retry_on_exec_bad_dsl_succeeds():
    """Executor rejects the first DSL (400), handler re-calls LLM at
    ``temperature=0.2`` and the second executor pass succeeds."""
    llm_seq = [
        (200, _llm_payload("from modules import *\nbroken(")),
        (200, _llm_payload("from modules import *\nadd_component('Device', 'R', 'R1')")),
    ]
    exec_seq = [
        (400, {"detail": "AST SyntaxError: unmatched '('"}),
        (200, _exec_ok_payload()),
    ]
    client = _SeqAsyncClient(llm_seq, exec_seq)
    out = _run(handle_schgen_orchestration(
        user_prompt="resistor R1",
        http_client=client,
    ))
    assert out["model"] == SCHGEN_ALIAS
    assert out["choices"][0]["message"]["content"].startswith("(kicad_sch")
    assert out["ailiance"]["trace"]["dsl_retried"] is True
    # Two LLM calls + two executor calls.
    assert sum(1 for c in client.calls if "9362" in c[0]) == 2
    assert sum(1 for c in client.calls if "9410" in c[0]) == 2
    # The retry call must use the bumped temperature.
    assert client.llm_temperatures[0] == 0.2  # default orchestration temp
    assert client.llm_temperatures[1] == schgen_mod.handler.SCHGEN_DSL_RETRY_TEMPERATURE


def test_dsl_retry_only_once():
    """If the retry also fails ``exec_bad_dsl``, the handler must propagate
    the original error and NOT loop."""
    llm_seq = [
        (200, _llm_payload("from modules import *\nbroken(")),
        (200, _llm_payload("from modules import *\nstill broken(")),
    ]
    exec_seq = [
        (400, {"detail": "AST SyntaxError: unmatched '('"}),
        (400, {"detail": "AST SyntaxError: still unmatched '('"}),
    ]
    client = _SeqAsyncClient(llm_seq, exec_seq)
    with pytest.raises(SchGenError) as exc:
        _run(handle_schgen_orchestration(
            user_prompt="resistor R1",
            http_client=client,
        ))
    assert exc.value.code == "exec_bad_dsl"
    # Exactly one retry — two LLM calls, two executor calls, and that's it.
    assert sum(1 for c in client.calls if "9362" in c[0]) == 2
    assert sum(1 for c in client.calls if "9410" in c[0]) == 2


def test_no_retry_on_executor_ok_first():
    """Nominal path: executor returns 200 on the first call → no retry."""
    llm_seq = [(200, _llm_payload("from modules import *\nadd_component('Device', 'R', 'R1')"))]
    exec_seq = [(200, _exec_ok_payload())]
    client = _SeqAsyncClient(llm_seq, exec_seq)
    out = _run(handle_schgen_orchestration(
        user_prompt="resistor R1",
        http_client=client,
    ))
    assert out["ailiance"]["trace"]["dsl_retried"] is False
    assert sum(1 for c in client.calls if "9362" in c[0]) == 1
    assert sum(1 for c in client.calls if "9410" in c[0]) == 1


def test_orchestration_content_is_raw_text_and_b64_on_extension():
    """S5-fix: choices[0].message.content must be raw utf-8 .kicad_sch text,
    while the base64 envelope is mirrored on extensions.ailiance.kicad_sch_b64
    for legacy binary-safe consumers."""
    raw_sch = "(kicad_sch (version 20231120) (generator schgen))"
    client = _FakeAsyncClient(
        exec_response={"kicad_sch_b64": base64.b64encode(raw_sch.encode()).decode()},
    )
    out = _run(handle_schgen_orchestration(
        user_prompt="single resistor",
        http_client=client,
    ))
    content = out["choices"][0]["message"]["content"]
    assert content == raw_sch  # raw, no b64
    b64 = out["ailiance"]["kicad_sch_b64"]
    assert base64.b64decode(b64).decode("utf-8") == raw_sch

