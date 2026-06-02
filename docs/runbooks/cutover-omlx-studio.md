# Runbook — Repoint the gateway at a new omlx Studio node

**What this covers:** moving the gateway's omlx backend (`OMLX_PORT = 8500`)
from the current MacStudio to a new one, without silently breaking the
omlx-routed domains or the function-calling fallback.

**Why a guard is needed:** the gateway hard-codes omlx model ids
(`FC_FALLBACK_MODEL` in `src/gateway/server.py`, `DOMAIN_TO_OMLX_MODEL` in
`src/router/domain_map.py`). omlx forwards an **unknown id to the HF Hub and
returns 404 at request time** — exactly when that route is exercised. A name
mismatch (4bit vs 8bit, `mlx-community/` prefix, a LoRA-fused id that was never
loaded) is invisible to unit tests and to a `/v1/models` name-diff. The
`verify_omlx_node.py` guard fires a real request per forwarded id and fails on
any 404.

## Preconditions on the new Studio

1. **omlx installed** from the audited vendored source (`ailiance/vendored`,
   Tier-0; do not `pip install omlx` from PyPI blind — supply-chain HITL).
2. **Models present** under the omlx model dir (`~/KIKI-Mac_tunner/models/`)
   for **every id the gateway forwards to omlx** — see the guard output for the
   exact list. The ids must match **byte-for-byte** (omlx does not fuzzy-match;
   `Qwen3-Coder-30B-A3B-Instruct-MLX-4bit` != `mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit`).
3. **omlx serving** on `:8500`, bound to the Tailscale interface so the gateway
   host can reach it:
   `caffeinate -is ~/omlx-venv/bin/omlx serve --model-dir ~/KIKI-Mac_tunner/models --host 0.0.0.0 --port 8500 --no-cache`
   plus the launchd plist `~/Library/LaunchAgents/cc.ailiance.omlx.plist`
   (RunAtLoad/KeepAlive). If the qwen36 multi-LoRA servers are used, bring up
   `:9360` / `:9361` and their plists too.

## Cutover steps

### 1. Reachability from the gateway host (electron-server)
The gateway routes omlx via a **direct Tailscale URL** (not a tunnel). The
gateway host MUST be able to reach the node's `:8500`, or the health monitor
marks it down and `_gate_port` silently reroutes every omlx domain to the
`HEALTH_FALLBACK_PORT` (Gemma) — degraded, not down, so easy to miss.

```bash
ssh electron-server 'curl -s -o /dev/null -w "%{http_code}\n" --max-time 10 http://<NEW-STUDIO-TS-IP>:8500/v1/models'
# expect 200. HTTP 000 = unreachable (firewall / omlx bound to localhost / wrong IP).
```

### 2. Update the worker URL
Point the gateway's omlx URL at the new node's Tailscale IP:
- `AILIANCE_WORKERS_JSON` (the `ailiance-gateway.service` EnvFile), and/or
- the systemd drop-in `/etc/systemd/system/ailiance-gateway.service.d/zzz-omlx.conf`.

Replace every `http://<OLD-IP>:8500` with `http://<NEW-IP>:8500`, then
`sudo systemctl daemon-reload`.

### 3. GATE — run the guard against the new node
From a host with the gateway repo + venv (the gateway host, or via an SSH
`-L 18500:localhost:8500` tunnel to the node):

```bash
cd /home/electron/ailiance
.venv/bin/python scripts/verify_omlx_node.py --omlx-url http://<NEW-IP>:8500
# exit 0 = every forwarded omlx id responds + FC tool-message sequence works.
# exit 1 = one or more ids 404 on this node  -> DO NOT cut over yet.
# exit 2 = FC fallback id served but tool-message sequence errored.
# exit 3 = node unreachable.
```

If exit 1, reconcile before cutover — pick one:
- **Load the missing models** into the node's omlx model dir under the exact ids
  the guard lists, or
- **Update the gateway config** (`DOMAIN_TO_OMLX_MODEL` / `FC_FALLBACK_MODEL`) to
  the ids the node actually serves, then re-run the guard. (Config change goes
  through a normal PR + the gateway test suite.)

Re-run until the guard exits 0.

### 4. Restart + final smoke test
```bash
sudo systemctl restart ailiance-gateway
# health
curl -s http://localhost:9300/v1/models | python3 -c 'import sys,json;print(len(json.load(sys.stdin)["data"]),"models")'
# FC end-to-end through the gateway (force-routes to 8002; omlx is the fallback)
curl -s http://localhost:9300/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"ailiance","max_tokens":48,"stream":false,
  "messages":[{"role":"user","content":"List files using the tool."}],
  "tools":[{"type":"function","function":{"name":"list_files","description":"list","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]}'
# expect 200 with tool_calls.
```

## Notes
- The guard is **precedence-aware**: it only probes ids whose domain resolves to
  `OMLX_PORT` via `get_worker_for_domain` (domains overridden to qwen36
  9360/9361 are not omlx routes and are skipped), plus `FC_FALLBACK_MODEL`.
- It is **idempotent / read-only** (max_tokens=1 pings) — safe against a live node.
- Everything else (router v8, the MiniLM encoder, the non-Studio workers
  kxkm-ai 8002 / Tower 9304) is independent of the Studio swap.
