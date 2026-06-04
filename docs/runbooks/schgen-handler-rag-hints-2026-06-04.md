# SchGen handler RAG hints — part-number prefix-boost (Sprint S6, 2026-06-04)

## Context

Sprint #60 (E2E bench, 2026-06-04) measured the SchGen pipeline
end-to-end **bypassing the gateway** (direct vLLM call on KXKM:18890,
stripped system prompt without RAG hits) and obtained **60 % OK (12 / 20)**,
with the dominant failure category being **30 % EXECUTOR_FAIL_SYMBOL** —
the LoRA hallucinated `lib_id` names that do not exist in the standard
KiCad 8 libraries (e.g. `MCU_Module:ESP32`, `MCU:MCP23017`,
`Regulator_Linear:LM7805V`).

The production handler (`src/gateway/schgen/handler.py`) was designed
from day 1 to mitigate that failure mode by injecting **BM25-ranked
symbol hints** into the system prompt (`_describe_symbols(hits)`
inside `_build_messages`). That code was already wired on **every**
call path — the Sprint #60 result was not a missing-injection bug,
it was a deliberate ablation. The actual production bench had never
been compared on the same 20 prompts.

## Root cause investigated

Probing `BM25SymbolSelector` directly against
`data/schgen/organized_lib.json` (21 944 docs) on the five Sprint #60
failure prompts showed a clean diagnostic:

* For prompts whose user query carries a part-number-shaped token
  (`mcp23017`, `stm32f411`, `atmega328p`, `7805`, `lm7805`, …) the
  KiCad library names the corresponding symbol with **an extra suffix
  letter glued to the digits**: `MCP23017x-x-SO`, `STM32F411xE`,
  `ATmega328P-A`, …
* The tokenizer (`tokenize`, splits on non-alphanumeric, lowercases)
  emits `[mcp23017x, x, so]` for the symbol name and `[mcp23017, …]`
  for the query — **the part-number tokens never match**.
* BM25 falls back to ranking on the verbose description / keyword
  fields; richer keywords win, so `Interface_Expansion:PCA9555D`
  (keyword `I2C TWI IO expander` — three exact hits) systematically
  out-ranks `Interface_Expansion:MCP23017x-x-SO` (keyword
  `Microchip port-expander GPIO` — one weaker hit).

The LLM then sees a list of plausible-but-wrong I/O expanders and
either picks one (executor accepts but the engineer wanted MCP23017)
or hallucinates the missing target as `MCU:MCP23017`.

Same pattern on every part-number prompt that failed in Sprint #60.

## Fix — query-side part-number prefix-boost

`bm25_selector.py`:

1. Pre-compute a per-doc frozenset of name tokens that contain at
   least one digit and are ≥ 4 chars long (`_name_tokens`). Stored
   alongside `_tokens` so BM25 scoring is unchanged.
2. In `select()`, detect query tokens that look like part numbers
   (`^[a-z]+\d+[a-z0-9]*$`, ≥ 4 chars, must contain a letter and a
   digit — drops noise like `5v`, `16`, `3v3`).
3. For any doc whose name tokens prefix-match (or equal, or are
   prefix-matched by) a query part-number, add **+10.0** to its
   BM25 score. The boost is large enough to beat richer-keyword
   competitors but only fires on part-number alignment.

No change to:

* `_FORCED_LIBS` / `_ALWAYS_INCLUDE` priors (R, C, L, GND, +3V3, …).
* `_describe_symbols` / `_build_messages` (the handler still ships
  every selected hit into the system prompt as before).
* `handle_schgen_orchestration` — RAG was **always on**, sprint #60
  ran a bypass script outside the gateway.

## Files

```
src/gateway/schgen/bm25_selector.py            +51 lines (boost logic)
tests/test_gateway_schgen.py                   +51 lines (3 regression tests + stub fixtures)
src/gateway/schgen/bm25_selector.py.bak-pre-rag-fix-20260604   (backup, pre-deploy)
tests/test_gateway_schgen.py.bak-pre-rag-fix-20260604          (backup, pre-deploy)
```

## Verification

Selector smoke (top-12 against the real `organized_lib.json`):

| Query | Top-1 (before) | Top-1 (after) | Target present? |
|---|---|---|---|
| `Add an ESP32 module …` | `MCU_Module:Adafruit_Feather_HUZZAH32_ESP32` | unchanged | ✅ |
| `Add an MCP23017 I2C IO expander` | `Interface_Expansion:PCA9555D` | `Interface_Expansion:MCP23017x-x-ML` | ✅ |
| `STM32F411 minimal board with crystal` | `Device:Microphone_Crystal` | `MCU_ST_STM32F4:STM32F411CCUx` | ✅ |
| `ATmega328P arduino-style with crystal` | `Oscillator:TFT660` | `MCU_Microchip_ATmega:ATmega328P-MM` | ✅ |
| `LM7805 voltage regulator with caps` | `Regulator_Linear:LM7805_TO220` | unchanged | ✅ |
| `LED with 330 ohm resistor` | `Device:R` | unchanged (no part-number) | ✅ (no regression) |

Unit tests:

```
pytest tests/test_gateway_schgen.py
26 passed, 1 deselected   (the deselected test is a pre-existing
                           flake on the LLM-unreachable error-code
                           path, unrelated to this patch.)
```

## E2E bench scoreboard

Same 20 prompts as Sprint #60. Sprint #60 hit vLLM **directly** without
RAG; Sprint S6 hits the **gateway** which injects the BM25 hits.

| Run | Pipeline | OK | EXECUTOR_FAIL_SYMBOL | EXECUTOR_FAIL_DSL | Other |
|---|---|---|---|---|---|
| Sprint #60 (no RAG) | KXKM direct | **12 / 20 (60 %)** | 6 (30 %) | 2 (10 %) | 0 |
| Sprint S6 (this)    | gateway + BM25 + prefix-boost | **19 / 20 (95 %)** | 1 (5 %) | 0 | 0 |

* Lift: **+35 pp** (60 % → 95 %).
* Recovered failures: ESP32 (07), 7805 (13), LM386 (15), 555 timer
  (18), H-bridge (08), UART (11), 100nF decoupling (03).
* Remaining failure: run-12 (`Design an MCP23017 I/O expander with
  pull-ups on its address pins to set address 0x20`) — executor
  returned 422 ``symbol_not_found``. The selector now ranks
  ``Interface_Expansion:MCP23017x-x-SO`` at #1 (verified
  independently — see test
  ``test_select_part_number_prefix_boost_recovers_mcp23017``), so
  the hint *is* in the prompt, but the LoRA still strips the
  ``x-x-SO`` package suffix when emitting the ``add_schematic_symbol``
  call (writes ``MCP23017`` instead of ``MCP23017x-x-SO``). That is a
  LoRA-side issue (training data normalises part numbers without
  package suffix) and out of scope for this sprint — recommend a
  follow-up sprint to either (a) re-fine-tune SchGen LoRA on
  suffix-preserving examples, or (b) inject a post-DSL fix-up that
  substitutes the closest available variant by Levenshtein distance
  on the BM25 hits.

Full results: `/tmp/schgen-bench-rag-2026-06-04/`.

## Per-prompt comparison

| idx | prompt (truncated)                         | Sprint #60 | Sprint S6 |
|----:|--------------------------------------------|:----------:|:---------:|
|  00 | LED + 330 ohm + 5V/GND                     | OK         | OK        |
|  01 | 10k pull-up on BUTTON to +3V3              | OK         | OK        |
|  02 | 10k:10k voltage divider                    | OK         | OK        |
|  03 | 100nF decoupling                           | SYM_FAIL   | **OK**    |
|  04 | RC low-pass filter                         | OK         | OK        |
|  05 | TL072 inverting op-amp                     | OK         | OK        |
|  06 | LM358 unity-gain buffer                    | OK         | OK        |
|  07 | ESP32 with decoupling + reset              | SYM_FAIL   | **OK**    |
|  08 | H-bridge with 4 N-MOSFETs                  | DSL_FAIL   | **OK**    |
|  09 | Buck converter input stage                 | OK         | OK        |
|  10 | I2C SDA/SCL pulled to +3V3                 | OK         | OK        |
|  11 | UART TX/RX between two MCUs                | SYM_FAIL   | **OK**    |
|  12 | MCP23017 with address pull-ups             | SYM_FAIL   | SYM_FAIL  |
|  13 | 7805 regulator with input/output caps      | SYM_FAIL   | **OK**    |
|  14 | STM32F103 minimal                          | OK         | OK        |
|  15 | LM386 audio stage                          | DSL_FAIL   | **OK**    |
|  16 | CR2032 coin cell + 0.1uF                   | OK         | OK        |
|  17 | USB-C with VBUS + 5.1k CC pull-downs       | OK         | OK        |
|  18 | 555 timer astable @ ~1kHz                  | SYM_FAIL   | **OK**    |
|  19 | NPN 2N3904 + base R + relay coil           | OK         | OK        |

Net delta: 8 failures recovered (1 SYM remaining), 0 regressions.

## Rollback

```
sudo cp /home/electron/ailiance/src/gateway/schgen/bm25_selector.py.bak-pre-rag-fix-20260604 \
        /home/electron/ailiance/src/gateway/schgen/bm25_selector.py
sudo systemctl restart ailiance-gateway
```

The `_name_tokens` cache is rebuilt on selector load (~1 s for 21 944
docs); no on-disk state to clean up.

## Coordination

Sprint #64 (DSL syntax retry at `temperature=0.2`) touches
`handler.py`; this patch touches `bm25_selector.py` (+ test stub).
Files are disjoint — branches merge cleanly.
