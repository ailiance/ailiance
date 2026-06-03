# Runbook — schgen-proxy (Studio harmony strip)

**Sprint 61 (2026-06-04).** FastAPI proxy on Studio that strips `<|channel|>analysis|commentary` segments from `gpt-oss-20b` SchGen responses before they leave the box, saving bandwidth on the autossh tunnel and giving a clean DSL response to any caller (gateway or direct).

## Topology

```
caller -> electron-server :9362 (autossh tunnel) -> studio :9362 (proxy/uvicorn)
                                                     |
                                                     v
                                                  studio 127.0.0.1:9363 (mlx_lm.server)
                                                     |
                                                     v
                                            gpt-oss-20b-MLX-fp16-schgen-fused-full
```

- Public port on Studio: **9362** (uvicorn `server:app`)
- Backend, loopback only: **9363** (`mlx_lm.server`)
- `max_tokens` is bumped to >= 8192 (long Harmony analysis chains were truncating the `final` segment before)
- Streaming is downgraded to non-stream (can't strip mid-stream without a token buffer; revisit if needed)

## Files on Studio

- `~/ailiance-stack/schgen-proxy/server.py` — proxy
- `~/Library/LaunchAgents/cc.ailiance.schgen-backend.plist` — mlx_lm.server on :9363
- `~/Library/LaunchAgents/cc.ailiance.schgen.plist` — uvicorn proxy on :9362
- Logs: `~/Library/Logs/cc.ailiance.schgen-backend{,err}.log`, `~/Library/Logs/cc.ailiance.schgen-proxy{,err}.log`

## Files in repo

- `studio/schgen-proxy/server.py`
- `studio/schgen-proxy/cc.ailiance.schgen-backend.plist`
- `studio/schgen-proxy/cc.ailiance.schgen.plist`

## Deploy / reload

```bash
# On Studio (interactive session, not SSH-only):
launchctl unload ~/Library/LaunchAgents/cc.ailiance.schgen.plist
launchctl unload ~/Library/LaunchAgents/cc.ailiance.schgen-backend.plist
launchctl load   ~/Library/LaunchAgents/cc.ailiance.schgen-backend.plist
launchctl load   ~/Library/LaunchAgents/cc.ailiance.schgen.plist
```

**Caveat (2026-06-04):** `launchctl load|bootstrap` via plain SSH returns
"Domain does not support specified action" because the user has no aqua
session. Until next physical login on Studio, the services run via
`nohup` (PIDs noted in sprint commit). The plists are correct and will
auto-load at next user-login.

## Smoke

```bash
# Direct on Studio
curl -s http://localhost:9362/healthz
curl -s -X POST http://localhost:9362/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"/Users/ailiance/ailiance-stack/bases/gpt-oss-20b-MLX-fp16-schgen-fused-full",
       "messages":[{"role":"user","content":"Connect a 10k pullup..."}],
       "max_tokens":1024,"temperature":0.1}'

# Via tunnel from electron-server
curl -s http://127.0.0.1:9362/healthz
```

A stripped response has `choices[].harmony_stripped == true` and
`x_proxy.harmony_stripped == true` on the envelope. Content is the
post-`<|channel|>final<|message|>` payload only.

## Interaction with Sprint 59 (gateway-side regex)

The gateway parser (`src/gateway/schgen/handler.py`) still runs and is
idempotent. On a stripped response from this proxy, the gateway regex
finds no markers and returns the content verbatim. Two layers of belt
and braces; safe to keep both.

## Rollback

```bash
# Stop the proxy + backend on Studio, restore previous plist:
kill <proxy_pid> <backend_pid>
cp ~/Library/LaunchAgents/cc.ailiance.schgen.plist.bak-sprint61 \
   ~/Library/LaunchAgents/cc.ailiance.schgen.plist
launchctl load ~/Library/LaunchAgents/cc.ailiance.schgen.plist
```

The autossh tunnel on electron-server does not need to be touched —
port 9362 mapping is unchanged.
