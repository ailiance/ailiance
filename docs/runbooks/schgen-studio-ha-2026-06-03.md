# SchGen Studio HA backup runbook (2026-06-03)

## Topology

Gateway alias `ailiance-schgen-kicad` is served by two interchangeable workers:

| Role    | URL                              | Model directory                                             |
|---------|----------------------------------|-------------------------------------------------------------|
| Primary | http://10.2.0.237:18890          | vLLM on KXKM-AI (alias `schgen`, gpt-oss-20b mxfp4)        |
| Backup  | http://127.0.0.1:9362            | mlx-lm.server on Studio via autossh tunnel                  |

The backup serves a BF16 MoE checkpoint with SchGen attention LoRA fused
into the base weights (expert-LoRA delta omitted — mxfp4 requant out of
scope for this sprint).

## Failover behaviour

`src/gateway/schgen/handler.py::_llm_call` tries the primary first.
If the primary raises `httpx.ConnectError`, `ConnectTimeout`,
`ReadTimeout`, `RemoteProtocolError`, or returns HTTP >= 500, the
request is retried against `SCHGEN_LLM_BACKUP_URL` with model name
`SCHGEN_LLM_BACKUP_MODEL`. A `schgen.failover` warning is emitted
to journald with the primary URL, backup URL, and the underlying error.

## Configuration

Drop-in `/etc/systemd/system/ailiance-gateway.service.d/schgen-kxkm.conf`:

```
[Service]
Environment="SCHGEN_LLM_URL=http://10.2.0.237:18890"
Environment="SCHGEN_LLM_MODEL=schgen"
Environment="SCHGEN_LLM_BACKUP_URL=http://127.0.0.1:9362"
Environment="SCHGEN_LLM_BACKUP_MODEL=/Users/ailiance/ailiance-stack/bases/gpt-oss-20b-MLX-bf16-moe-schgen-fused"
```

## Studio worker

- Conversion: `mlx_lm.convert --hf-path ~/ailiance-stack/bases/gpt-oss-20b-PT --mlx-path ~/ailiance-stack/bases/gpt-oss-20b-MLX-bf16-moe --dtype bfloat16` using the forked mlx-lm (`pip install git+https://github.com/electron-rare/mlx-lm.git@feat/gpt-oss-bf16-and-moe-lora`). Output is ~13 GB across three safetensors shards because the MoE experts stay in packed mxfp4 layout.
- Fusion: `/tmp/fuse_schgen.py` (kept on Studio) loads the HF PEFT adapter `~/ailiance-stack/adapters/microsoft-SchGen`, multiplies attention LoRA factors with `scale = alpha/r = 16/8`, and folds the delta into `model.layers.X.self_attn.{q,k,v,o}_proj.weight` for all 24 layers. Output goes to `~/ailiance-stack/bases/gpt-oss-20b-MLX-bf16-moe-schgen-fused` (same 13 GB; only the attention weights are rewritten).
- Server: `mlx_lm.server --model ~/ailiance-stack/bases/gpt-oss-20b-MLX-bf16-moe-schgen-fused --host 0.0.0.0 --port 9362`.
- Persistence: `~/Library/LaunchAgents/cc.ailiance.schgen.plist` (`KeepAlive=true`, `RunAtLoad=true`). `launchctl bootstrap gui/UID` requires an active aqua session; SSH sessions fall back to `nohup caffeinate -is python -m mlx_lm.server ...` until the next physical login picks up the plist.

## Tunnel

`/etc/systemd/system/ailiance-schgen-tunnel.service` runs autossh
from electron-server to `ailiance@100.122.254.98` (Studio Tailscale,
user fixed from `clems` -> `ailiance` on 2026-06-03) forwarding
`127.0.0.1:9362 -> studio:9362`.

## Smoke commands

```
# Primary path
curl -m 60 http://127.0.0.1:9300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ailiance-schgen-kicad","messages":[{"role":"user","content":"3V3 LDO"}],"max_tokens":1500}'

# Tunnel direct
curl -m 60 http://127.0.0.1:9362/v1/models

# Force failover: edit schgen-kxkm.conf and set SCHGEN_LLM_URL=http://10.2.0.237:18999
sudo systemctl restart ailiance-gateway.service
```

## Rollback

If the patch causes regressions, revert with:

```
git revert <commit>
```

Or unset the backup env to restore single-worker behaviour:

```
sudo sed -i '/SCHGEN_LLM_BACKUP/d' /etc/systemd/system/ailiance-gateway.service.d/schgen-kxkm.conf
sudo systemctl daemon-reload
sudo systemctl restart ailiance-gateway.service
```

## Latency (measured 2026-06-03)

- Direct on Studio: `/v1/models` ~0 ms, 120-token gen ~5 s
- Tunnel from electron-server: `/v1/models` ~80 ms
- Failover path (primary 18999 -> backup 9362, 1500 tokens): ~23 s
- Primary path (KXKM vLLM, 1500 tokens via gateway): ~14 s

---

## FP16 full-LoRA variant (2026-06-04)

Sprint #57 shipped the BF16-MoE backup with the **attention LoRA only** because
re-fusing the r=256 expert LoRA into the packed mxfp4 experts was out of scope.
This addendum documents the **fp16 dequantised** variant that fuses BOTH the
attention (r=8) AND expert (r=256) LoRAs.

### Why

- Re-running the convert with `--dequantize --dtype float16` unpacks the
  mxfp4 experts to plain fp16 (bf16 in practice — `cast_predicate` leaves the
  expert tensors as bf16) and *splits* the packed `gate_up_proj` into
  `gate_proj` and `up_proj` per-expert by interleaved-row slicing
  (`B[::2]` -> gate, `B[1::2]` -> up).
- Plain fp16/bf16 tensors are trivial to update in place, so the expert
  LoRA (r=256, alpha=16, scale = 16/256 = 0.0625) can be folded directly
  with no re-quantisation step.
- The attention LoRA (r=8, alpha=16, scale = 2.0) is folded the same way
  as in sprint #57.

### Layout

| Path | Size | Content |
| --- | --- | --- |
| `~/ailiance-stack/bases/gpt-oss-20b-PT` | 38 GB | original HF mxfp4 |
| `~/ailiance-stack/bases/gpt-oss-20b-MLX-bf16-moe` | 13 GB | packed mxfp4 experts + bf16 attn |
| `~/ailiance-stack/bases/gpt-oss-20b-MLX-bf16-moe-schgen-fused` | 13 GB | attention LoRA only (sprint #57) |
| `~/ailiance-stack/bases/gpt-oss-20b-MLX-fp16` | 39 GB | dequantised, attention fp16, experts bf16 (cast_predicate) |
| `~/ailiance-stack/bases/gpt-oss-20b-MLX-fp16-schgen-fused-full` | 39 GB | **attention + expert LoRAs fused** (this variant) |

### Fusion math

```
W_eff = W + (B @ A) * (alpha / r)
```

* Attention `{q,k,v,o}_proj.weight`: r=8, alpha=16 -> scale 2.0
* Experts `down_proj.weight` (layers 7, 15, 23): r=256, alpha=16 -> scale 0.0625
* Experts `gate_up_proj`: same scale, then `B[::2]` (rows) -> dW for
  `gate_proj`, `B[1::2]` -> dW for `up_proj`. Each per-expert weight has
  shape `(32, 2880, 2880)`, broadcast the same `(2880, 2880)` delta across
  all 32 experts.

96 attention deltas (24 layers x 4 modules) + 9 expert deltas (3 layers x
{gate, up, down}) fused. Adapter `target_parameters` in `adapter_config.json`
applies a single LoRA to the full per-layer experts tensor, so the delta is
broadcast across experts rather than per-expert.

### Cutover

`~/Library/LaunchAgents/cc.ailiance.schgen.plist` was updated in place
(`sed -i.bak`) so the `--model` arg points to the fp16-fused-full path.
The current process was started by hand via `nohup` because launchd
bootstrap requires a GUI session (not available over SSH); at the next
user login the LaunchAgent will pick up the new model automatically.

```
nohup /usr/bin/caffeinate -is \
  /Users/ailiance/ailiance-stack/gptoss-venv/bin/python \
  -m mlx_lm.server \
  --model /Users/ailiance/ailiance-stack/bases/gpt-oss-20b-MLX-fp16-schgen-fused-full \
  --host 0.0.0.0 --port 9362 \
  > ~/Library/Logs/cc.ailiance.schgen.log \
  2> ~/Library/Logs/cc.ailiance.schgen.err.log < /dev/null &
```

The tunnel `ailiance-schgen-tunnel.service` and the gateway env
(`SCHGEN_LLM_BACKUP_URL`, `SCHGEN_LLM_BACKUP_MODEL`) are unchanged.

### Smoke (2026-06-04)

| Variant | Status | Latency 300 tokens | Notes |
| --- | --- | --- | --- |
| `bf16-moe-schgen-fused` (sprint #57, attention only) | replaced | n/a | superseded |
| `fp16-schgen-fused-full` (this) | LIVE on :9362 | ~80 s (cold start) -> ~4 tok/s | analysis channel still consumes most output |
| KXKM vLLM primary :8000 | DOWN | n/a | systemd unit needs manual restart, separate sprint |

The gpt-oss harmony output keeps the model in the `analysis` channel for
several hundred reasoning tokens even on a single-resistor prompt. This is
**not** a regression vs the attention-only variant: the same behaviour was
observed in sprint #57 smoke. A separate sprint will need to disable
`enable_thinking` on the SchGen handler side or add a stop token on
`<|channel|>final` to extract just the kicad_sch payload.

A direct A/B quality comparison vs KXKM is **not possible** until
`:8000` (KXKM vLLM SchGen primary) is back online.

### Disk delta

- bf16-moe family stays on disk for emergency rollback (13 GB total for
  base + fused).
- fp16-fused-full = 39 GB net new. Studio has 4.8 TB free, no pressure.
- Base `gpt-oss-20b-MLX-fp16` (39 GB) can be deleted after the fused
  variant is validated end-to-end; we keep it for now to avoid a 20-min
  reconvert if the fuse needs to be redone.

### Rollback

Switch the plist `--model` back to
`/Users/ailiance/ailiance-stack/bases/gpt-oss-20b-MLX-bf16-moe-schgen-fused`
and `launchctl unload && load`. No gateway change required.
