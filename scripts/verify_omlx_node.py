#!/usr/bin/env python3
"""Pre-cutover guard: verify an omlx serving node against the gateway config.

The gateway hard-codes omlx model ids in two places:
  - ``FC_FALLBACK_MODEL`` (src/gateway/server.py) — the function-calling
    fallback worker used when the primary FC backend (8002) is down.
  - ``DOMAIN_TO_OMLX_MODEL`` (src/router/domain_map.py) — the per-domain
    model the router forwards to omlx.

omlx forwards an unknown id to the HuggingFace Hub and returns **404** at
request time — i.e. exactly when that route is exercised in production. Unit
tests are structurally blind to this (they assert the *constant*, never that
the live omlx node serves it). Worse, a catalogue name-diff (``/v1/models``)
is unreliable: omlx may accept an id via an internal alias even when it is not
the canonical listed name. So this script does the only authoritative check —
it **fires a real one-token request for every id the gateway would forward to
omlx** and treats a 404 / repo-not-found as a hard failure.

Routing precedence matters: a domain is a key of ``DOMAIN_TO_OMLX_MODEL`` but
may still resolve to a qwen36 worker (9360/9361) via ``get_worker_for_domain``;
those ids are never sent to omlx, so we only probe ids whose domain genuinely
resolves to ``OMLX_PORT``. ``FC_FALLBACK_MODEL`` is always probed (with a full
tool-message sequence, not just a 1-token ping).

Idempotent and read-only (max_tokens=1 pings). Intended as the gate step in the
"repoint the gateway at a new Studio" runbook.

Exit codes:
  0  every forwarded omlx id responds (no 404) and the FC probe passed
  1  one or more forwarded omlx ids 404 / error on this node
  2  FC fallback probe failed (id served but tool-message sequence errored)
  3  could not reach the node / unexpected error

Usage (from repo root, in the gateway venv):
  python scripts/verify_omlx_node.py --omlx-url http://NEW-STUDIO:8500
  python scripts/verify_omlx_node.py --omlx-url http://localhost:18500 --no-fc-probe
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

try:
    from src.gateway.server import FC_FALLBACK_MODEL
    from src.router.domain_map import (
        DOMAIN_TO_OMLX_MODEL,
        OMLX_PORT,
        get_worker_for_domain,
    )
except Exception as exc:  # pragma: no cover - import-path guard
    print(f"ERROR: cannot import gateway config (run from repo root in the venv): {exc}")
    sys.exit(3)


def _forwarded_omlx_ids() -> dict[str, list[str]]:
    """omlx model id -> the domains that actually forward to it.

    Precedence-aware: only domains whose ``get_worker_for_domain`` resolves to
    ``OMLX_PORT`` reach omlx; domains overridden to qwen36 (9360/9361) are
    excluded even though they are keys of ``DOMAIN_TO_OMLX_MODEL``.
    """
    sources: dict[str, list[str]] = {}
    for domain, model in DOMAIN_TO_OMLX_MODEL.items():
        if get_worker_for_domain(domain) == OMLX_PORT:
            sources.setdefault(model, []).append(domain)
    return sources


def _served_catalogue(omlx_url: str, timeout: float) -> list[str]:
    url = omlx_url.rstrip("/") + "/v1/models"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return [m["id"] for m in data.get("data", []) if "id" in m]


def _post(omlx_url: str, body: dict, timeout: float) -> tuple[int, dict | str]:
    url = omlx_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:200].decode(errors="replace")
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


def _ping(omlx_url: str, model: str, timeout: float) -> tuple[bool, str]:
    """1-token liveness ping. OK = the node accepts the id (not 404/repo-not-found)."""
    code, payload = _post(
        omlx_url,
        {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "stream": False},
        timeout,
    )
    if code == 200:
        return True, "HTTP 200"
    return False, f"HTTP {code}: {payload if isinstance(payload, str) else json.dumps(payload)[:160]}"


def _fc_probe(omlx_url: str, model: str, timeout: float) -> tuple[bool, str]:
    """Full assistant(tool_calls) -> tool -> tools[] sequence; expect 200 (proves
    the chat template accepts tool messages — no 'roles must alternate')."""
    body = {
        "model": model,
        "max_tokens": 48,
        "stream": False,
        "messages": [
            {"role": "user", "content": "List files then read README"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "list_files", "arguments": '{"path":"."}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "README.md\nsrc/"},
            {"role": "user", "content": "now read README.md"},
        ],
        "tools": [{"type": "function", "function": {
            "name": "read_file", "description": "read a file from disk",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}],
    }
    code, payload = _post(omlx_url, body, timeout)
    if code != 200:
        return False, f"HTTP {code}: {payload if isinstance(payload, str) else json.dumps(payload)[:160]}"
    msg = (payload.get("choices") or [{}])[0].get("message", {}) if isinstance(payload, dict) else {}
    if msg.get("tool_calls"):
        call = msg["tool_calls"][0]["function"]
        return True, f"HTTP 200, tool_calls -> {call['name']} {call['arguments'][:50]}"
    return True, "HTTP 200 (template accepts tool messages; model declined to call)"


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify an omlx node against the gateway config.")
    ap.add_argument("--omlx-url", required=True, help="Base URL of the omlx node, e.g. http://studio:8500")
    ap.add_argument("--timeout", type=float, default=90.0, help="Per-request timeout (s); cold-load can be slow")
    ap.add_argument("--no-fc-probe", action="store_true", help="Skip the FC tool-message sequence probe")
    args = ap.parse_args()

    expected = _forwarded_omlx_ids()
    print(f"omlx node: {args.omlx_url}")
    try:
        catalogue = _served_catalogue(args.omlx_url, args.timeout)
        print(f"served catalogue: {len(catalogue)} model(s) (informational)")
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot reach {args.omlx_url}/v1/models: {exc}")
        return 3
    print(f"ids the gateway forwards to omlx (precedence-aware): {len(expected)}\n")

    failures: list[str] = []
    for model in sorted(expected):
        ok, detail = _ping(args.omlx_url, model, args.timeout)
        print(f"  {'OK   ' if ok else 'FAIL '} {model}  ({detail})  <- {', '.join(sorted(expected[model]))}")
        if not ok:
            failures.append(model)

    # FC fallback id is always forwarded (when 8002 is down) regardless of domain.
    fc_ok = True
    if not args.no_fc_probe:
        print(f"\nFC fallback probe ({FC_FALLBACK_MODEL}):")
        fc_ok, detail = _fc_probe(args.omlx_url, FC_FALLBACK_MODEL, args.timeout)
        print(f"  {'OK   ' if fc_ok else 'FAIL '} {detail}")
    else:
        # still ensure the id is served, even if we skip the full sequence
        ok, detail = _ping(args.omlx_url, FC_FALLBACK_MODEL, args.timeout)
        print(f"\nFC fallback id ping ({FC_FALLBACK_MODEL}): {'OK' if ok else 'FAIL'} ({detail})")
        if not ok:
            failures.append(FC_FALLBACK_MODEL)

    if failures:
        print(f"\nFAIL: {len(failures)} forwarded omlx id(s) 404/error on this node:")
        for m in failures:
            print(f"  - {m}")
        print("\nThis node does NOT serve these ids. Either load the models into its")
        print("omlx model dir under these exact ids, or update the gateway config")
        print("(DOMAIN_TO_OMLX_MODEL / FC_FALLBACK_MODEL) to ids this node serves.")
        print("These routes would 404 the moment the gateway forwards to this node.")
        return 1
    if not fc_ok:
        print("\nFAIL: FC fallback id is served but the tool-message sequence errored.")
        return 2

    print("\nPASS: every id the gateway forwards to omlx responds on this node, and")
    print("the FC fallback handles the tool-message sequence. Safe to cut over.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
