#!/usr/bin/env bash
# Bootstrap the SchGen symbol library on a fresh gateway host.
#
# The lite JSON (~4 MB, 21944 symbols, 217 libs) is generated from the
# full ``organized_lib.json`` (~666 MB) produced by
# ``scripts/scan_kicad_symbols.py``. The ``symbol`` (geometry) field is
# dropped — only ``name``, ``description``, ``keywords`` are kept, which
# is all BM25 reads. Verified 2026-06-02: recall identical to full on 5
# probe queries.
#
# Run from the repo root:
#   bash scripts/bootstrap_schgen.sh /path/to/organized_lib.json
#
# Outputs: ``data/schgen/organized_lib.json`` (gitignored; ``SCHGEN_LIB_PATH``
# points here by default).
set -euo pipefail

SRC="${1:?usage: bootstrap_schgen.sh <full organized_lib.json>}"
DST="${SCHGEN_LIB_PATH:-data/schgen/organized_lib.json}"

mkdir -p "$(dirname "$DST")"

python3 - "$SRC" "$DST" <<'PY'
import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
data = json.load(open(src))
out = {}
nl = ns = 0
for lib, entries in data.items():
    slim = []
    for e in entries:
        slim.append({k: e[k] for k in ("name", "description", "keywords") if k in e})
        ns += 1
    out[lib] = slim
    nl += 1
json.dump(out, open(dst, "w"), ensure_ascii=False)
print(f"libs={nl} syms={ns} -> {dst} ({os.path.getsize(dst)/1e6:.2f} MB)")
PY
