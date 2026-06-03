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
