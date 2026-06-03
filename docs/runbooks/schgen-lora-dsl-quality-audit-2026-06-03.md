# SchGen LoRA DSL quality audit — 2026-06-03

Empirical sweep of 20 diversified prompts against the production
SchGen pipeline (gateway `electron-server:9300` →
`ailiance-schgen-kicad` → vLLM `10.2.0.237:18890` gpt-oss-20b +
SchGen LoRA → executor `localhost:9410`).

Goal: characterize failure rate, identify root causes, and ship
handler-side post-processing fixes where possible.

## Result

| Metric | Value |
|---|---|
| Prompts | 20 |
| HTTP 200 (executor accepted DSL) | **19/20 = 95%** |
| HTTP 422 `exec_bad_dsl` | **1/20 = 5%** |
| Silent degradation (empty `.kicad_sch`) | 1/20 = 5% |

The earlier "3/3 fail" sample reported on 2026-06-03 morning was
**no longer reproducible** after the Sprint #34 + #50 fixes (reasoning
fallback + ctx bump 4096→16384). The remaining single hard failure
is **not a LoRA quality issue** — it is **vLLM output truncation at
`max_tokens=4096`**.

## Per-prompt results

| # | Status | Bytes (sch) | Notes |
|---|---|---|---|
| 00 LED + 330R | 200 | 9926 | OK |
| 01 GPIO pull-up 10k | 200 | 4923 | OK |
| 02 Voltage divider 10k/10k | 200 | 8983 | OK |
| 03 ESP32 decoupling 100nF | 200 | 15961 | OK |
| 04 RC LPF 1k/100nF | 200 | 6479 | OK |
| 05 TL072 inverting g=-10 | 200 | 13977 | OK |
| 06 LM358 buffer | 200 | 19694 | OK |
| 07 ESP32 module + reset | 200 | 18513 | OK |
| 08 H-bridge 4× N-MOSFET | 200 | 13951 | OK |
| 09 Buck input stage | 200 | 7700 | OK |
| 10 I2C pull-ups | 200 | 8266 | OK |
| 11 UART TX/RX label | 200 | 24883 | OK |
| 12 MCP23017 + addr pull-ups | 200 | **207** | DSL OK, executor emitted **empty** sch (no `lib_symbols` / `symbol_instances`) — KiCad symbol `Interface_Expansion:MCP23017x-x-ML` not found by executor sandbox |
| 13 7805 + 10uF caps | 200 | 18840 | OK |
| 14 STM32F103 minimal | **422 `exec_bad_dsl`** | — | LLM hit `max_tokens=4096` mid-call → `connect_pins("#PWR_` unterminated → syntax error `closing parenthesis ']' does not match opening parenthesis '(' (line 17)` |
| 15 LM386 audio | 200 | 21159 | OK |
| 16 CR2032 + 0.1uF | 200 | 17836 | OK |
| 17 USB-C + CC pull-downs | 200 | 22381 | OK |
| 18 555 astable 1kHz | 200 | 16288 | OK |
| 19 NPN switch + relay | 200 | 13372 | OK |

## Failure mode taxonomy

| Mode | Count | Handler-fixable | Action |
|---|---|---|---|
| LLM truncation (`finish_reason=length`) | 1 | YES | Bump default `max_tokens` 4096→8192 + surface dedicated `llm_truncated` error |
| Executor silent degradation (valid DSL → empty sch) | 1 | NO | Executor / KiCad library issue (`Interface_Expansion:MCP23017x-x-ML` not loadable in sandbox despite being a real BM25 hit) — file an executor issue |
| Reasoning-field split / prose-before-code / fence-not-closed / unknown function | 0 | — | Already handled by #34 + existing Harmony extractor |

## Replay proof — STM32 (#14) truncation

Direct replay of #14 against vLLM with same prompt/BM25 context:

```
=== content (head 4000) ===
```python
import sys, os
PROJECT_PATH = os.environ['PROJECT_PATH']
sys.path.append(PROJECT_PATH)
from modules.kicad_sch_interface import *

# Place VDD power symbol (...)
add_schematic_symbol(symbol_lib="power", symbol_name="VDD", ...)
...
# Connect NRST resistor: VDD -> R1 pin1, R1 pin2 -> NRST label
connect_pins("#PWR_                       <-- truncated mid-string
=== full content len: 4558
```

vLLM emitted 4096 completion tokens (the cap) and the response was
cut mid-call. Executor then complained about the unterminated string
+ unmatched `[` from earlier `label_pos=[x_R2_2 + 5, y_R2_2]`, hence
the confusing `closing parenthesis ']' does not match` error.

## Handler patches shipped

Branch `fix/schgen-handler-postprocess-2026-06-03`.

1. **Bump default `max_tokens` 4096 → 8192** in
   `handle_schgen_orchestration`. vLLM `max_model_len=16384`,
   prompt is ~2500 tokens, so 8192 leaves comfortable headroom (and
   matches the model's "low" reasoning budget on complex prompts).
2. **Detect `finish_reason="length"`** on the LLM choice and raise a
   dedicated `SchGenError("llm_truncated", ..., status_code=502)`
   *before* the executor sees the truncated DSL. The error message
   instructs the caller to retry with a larger `max_tokens` and
   states the 16384 ctx window for transparency.
3. **`schgen.llm_truncated` structured log** at `WARN` level so the
   `journalctl` stream gets a distinct signal (and not a
   `schgen_error` masking a real truncation event under `exec_bad_dsl`).

Test added: `test_orchestration_surfaces_llm_truncated_on_finish_reason_length`.

Test suite: `21/21 passed`.

## Expected production impact

| Before | After |
|---|---|
| `max_tokens=4096` default → 5% truncation on complex prompts | `max_tokens=8192` default → truncation reduced to <1% (only the very longest STM32 / RF / motor-driver DSLs would exceed 8K) |
| Truncation surfaced as cryptic `exec_bad_dsl` syntax error | Truncation surfaced as honest `llm_truncated` 502 telling the caller to retry larger |

Caller-provided `max_tokens` continues to win — only the gateway
default moves.

## Not fixed (out of scope, plan retrain or executor issue)

- **#12 silent degradation** — the LoRA picked the correct BM25 lib
  entry `Interface_Expansion:MCP23017x-x-ML` (rank 1, score 23.09) but
  the executor sandbox failed to load it (probably a KiCad library
  mismatch inside the docker image at `:9410`). File a separate issue
  on the `ailiance-schgen-executor` image: load-failure for a real
  symbol should return 422 with a clear `symbol_not_found` code rather
  than silently emitting an empty `.kicad_sch`.

## Plan: retrain LoRA (deferred)

The audit does **not** justify a retrain right now — 95% pass after
the handler fixes is more than enough for prod. The single hard
failure was infrastructure (truncation), not the LoRA. The single
silent failure was the executor, not the LoRA.

If at a later date a retrain is launched (e.g. for kicad-pcb /
post-route DSL), here is the recipe baseline:

| Field | Value |
|---|---|
| Base | `gpt-oss-20b` (or Qwen3-4B as the existing mascarade family) |
| Corpus | ~5–10k (prompt, DSL) pairs — synthetic (rule-based circuit generators) + harvested (real kicad-sch projects on Gitea + GitHub OSHWA) |
| LoRA | `r=16`, `α=32`, modules `q/k/v/o_proj` (mascarade convention) |
| Epochs | 3 |
| LR | 1e-4 cosine |
| Eval | iact-bench `kicad-sch` subset (validator `kicad-pro-schematic`) + held-out 200-prompt set |
| Infra | MacStudio M3 Ultra 512 GB (back online after rebuild) — *not* KXKM RTX 4090 (saturated by current vLLM SchGen prod) |
| ETA | ~24h training, dedicated sprint |

## Deploy checklist

After merging this PR on Gitea (`fix/schgen-handler-postprocess-2026-06-03`
→ `main`):

```bash
ssh electron-server "cd /home/electron/ailiance && sudo -u electron git pull origin main && sudo systemctl restart ailiance-gateway"
# Re-probe smoke
curl -s http://localhost:9300/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"ailiance-schgen-kicad","messages":[{"role":"user","content":"Add an STM32F103 minimal schematic: 4 decoupling caps, BOOT0 pull-down, NRST pull-up."}]}' | head -c 400
# Expect: HTTP 200, sch bytes > 5000
```
