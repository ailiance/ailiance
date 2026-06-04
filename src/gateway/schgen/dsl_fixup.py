"""Post-DSL fix-up: rewrite ``add_schematic_symbol`` lib_ids to match BM25 hits.

Sprint #65 (2026-06-04). The SchGen LoRA occasionally strips suffixes from
KiCad 8 symbol names (e.g. emits ``symbol_name="MCP23017"`` while the
on-disk symbol is ``MCP23017x-x-SO``), causing the executor to reject with
``symbol_not_found`` (422). Since the BM25 retrieval step returns the
correct full lib_id in the hints, we fuzzy-match the emitted ``(lib, name)``
pair against the BM25 candidate set and rewrite the DSL on close match.

The handler's system prompt instructs the model to emit kwarg form
(``add_schematic_symbol(symbol_lib="...", symbol_name="...", ...)``), so the
fix-up targets ``symbol_name="..."`` keyword arguments — it locates the
matching ``symbol_lib`` from the same call and looks up the best
``f"{symbol_lib}:{symbol_name}"`` candidate.

Strategy (in order):
1. Exact match -> no change.
2. Prefix match on the **name** part (candidate name starts with emitted
   name, |cand - emitted| <= 8 chars) -> high-confidence shortcut. Covers
   the suffix-strip case.
3. Fall back to :class:`difflib.SequenceMatcher` ratio >= ``_FUZZY_RATIO_MIN``
   AND Levenshtein distance <= ``_FUZZY_DISTANCE_MAX``.

Refusals:
* Emitted symbol_name of length <= 3 is skipped (false-positive guard).
* ``symbol_lib`` mismatch is required: we only re-target within the same
  library to avoid silent semantic drift.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Iterable

__all__ = ["fuzzy_match_lib_id", "fixup_dsl_lib_ids"]

# Matches a full add_schematic_symbol(...) call body (lazy, stops at the
# first closing paren — the call body never contains nested parens in
# canonical SchGen DSL).
_CALL_RE = re.compile(
    r'add_schematic_symbol\(([^)]*)\)',
    re.DOTALL,
)

# Inside the call body, grab symbol_lib=... and symbol_name=... kwargs.
_LIB_KW_RE = re.compile(r'symbol_lib\s*=\s*[\'"]([^\'"]+)[\'"]')
_NAME_KW_RE = re.compile(r'symbol_name\s*=\s*[\'"]([^\'"]+)[\'"]')
# Also accept the legacy positional form: add_schematic_symbol("REF", "Lib:Name", ...)
_POS_RE = re.compile(
    r'^\s*[\'"]([^\'"]+)[\'"]\s*,\s*[\'"]([^\'"]+):([^\'"]+)[\'"]'
)
# Reference kwarg for log context (optional).
_REF_KW_RE = re.compile(r'reference\s*=\s*[\'"]([^\'"]+)[\'"]')

_FUZZY_DISTANCE_MAX = 3
_FUZZY_RATIO_MIN = 0.85
_MIN_EMITTED_NAME_LEN = 4
_PREFIX_MAX_TAIL = 8


def _levenshtein(a: str, b: str) -> int:
    """Classic iterative Levenshtein distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def fuzzy_match_lib_id(
    emitted_lib: str,
    emitted_name: str,
    candidates: Iterable[str],
) -> tuple[str, str] | None:
    """Return best ``(lib, name)`` from ``candidates`` close enough to the
    ``(emitted_lib, emitted_name)`` pair, else ``None``.

    Candidates are full ``"Lib:Name"`` strings (BM25 ``hit.lib_name:hit.name``).
    We restrict matching to candidates sharing the same ``lib`` to avoid
    silently relocating a symbol across libraries.
    """
    if not emitted_name or len(emitted_name) < _MIN_EMITTED_NAME_LEN:
        return None
    same_lib = []
    for cand in candidates:
        if ":" not in cand:
            continue
        lib, name = cand.split(":", 1)
        if lib == emitted_lib:
            same_lib.append((lib, name))
    if not same_lib:
        return None

    # Pass 0 — exact.
    for lib, name in same_lib:
        if name == emitted_name:
            return (lib, name)

    # Pass 1 — prefix shortcut on the name (covers suffix strip).
    for lib, name in same_lib:
        if (
            name.startswith(emitted_name)
            and 0 < (len(name) - len(emitted_name)) <= _PREFIX_MAX_TAIL
        ):
            return (lib, name)

    # Pass 2 — ratio + distance on name.
    best = None
    best_ratio = 0.0
    for lib, name in same_lib:
        ratio = SequenceMatcher(None, emitted_name, name).ratio()
        if ratio < _FUZZY_RATIO_MIN or ratio <= best_ratio:
            continue
        dist = _levenshtein(emitted_name, name)
        if dist > _FUZZY_DISTANCE_MAX:
            continue
        best = (lib, name)
        best_ratio = ratio
    return best


def _process_call_body(
    body: str,
    cand_set: set[str],
    cand_list: list[str],
    fixups: list[dict],
    logger,
) -> str:
    """Rewrite ``symbol_name="..."`` inside one call body when fuzzy match."""
    lib_m = _LIB_KW_RE.search(body)
    name_m = _NAME_KW_RE.search(body)
    if lib_m and name_m:
        emitted_lib = lib_m.group(1)
        emitted_name = name_m.group(1)
        combined = f"{emitted_lib}:{emitted_name}"
        if combined in cand_set:
            return body
        match = fuzzy_match_lib_id(emitted_lib, emitted_name, cand_list)
        if not match or match[1] == emitted_name:
            return body
        new_name = match[1]
        ref_m = _REF_KW_RE.search(body)
        refdes = ref_m.group(1) if ref_m else "?"
        fixups.append({
            "refdes": refdes,
            "emitted": combined,
            "corrected": f"{emitted_lib}:{new_name}",
        })
        if logger is not None:
            try:
                logger.warning(
                    "schgen.lib_id_fuzzy_fix",
                    refdes=refdes,
                    emitted=combined,
                    corrected=f"{emitted_lib}:{new_name}",
                )
            except TypeError:
                logger.warning(
                    "schgen.lib_id_fuzzy_fix refdes=%s emitted=%s corrected=%s",
                    refdes, combined, f"{emitted_lib}:{new_name}",
                )
        # Substitute the new name in-place inside this body only.
        start, end = name_m.start(1), name_m.end(1)
        return body[:start] + new_name + body[end:]

    # Positional fallback: add_schematic_symbol("U1", "Lib:Name", ...)
    pos_m = _POS_RE.match(body)
    if pos_m:
        refdes = pos_m.group(1)
        emitted_lib = pos_m.group(2)
        emitted_name = pos_m.group(3)
        combined = f"{emitted_lib}:{emitted_name}"
        if combined in cand_set:
            return body
        match = fuzzy_match_lib_id(emitted_lib, emitted_name, cand_list)
        if not match or match[1] == emitted_name:
            return body
        new_name = match[1]
        fixups.append({
            "refdes": refdes,
            "emitted": combined,
            "corrected": f"{emitted_lib}:{new_name}",
        })
        if logger is not None:
            try:
                logger.warning(
                    "schgen.lib_id_fuzzy_fix",
                    refdes=refdes,
                    emitted=combined,
                    corrected=f"{emitted_lib}:{new_name}",
                )
            except TypeError:
                logger.warning(
                    "schgen.lib_id_fuzzy_fix refdes=%s emitted=%s corrected=%s",
                    refdes, combined, f"{emitted_lib}:{new_name}",
                )
        # Replace just the symbol_name occurrence within the matched quoted pair.
        old_pair = f'"{emitted_lib}:{emitted_name}"'
        new_pair = f'"{emitted_lib}:{new_name}"'
        return body.replace(old_pair, new_pair, 1)

    return body


def fixup_dsl_lib_ids(
    dsl: str,
    bm25_lib_ids: Iterable[str],
    logger=None,
) -> tuple[str, list[dict]]:
    """Rewrite ``add_schematic_symbol`` lib_ids to closest BM25 hit.

    Handles both the canonical kwarg form
    (``symbol_lib="Lib", symbol_name="Name"``) and the legacy positional
    form (``"REF", "Lib:Name"``).
    """
    cand_set = set(bm25_lib_ids)
    cand_list = list(cand_set)
    fixups: list[dict] = []

    def _repl(m: re.Match[str]) -> str:
        body = m.group(1)
        new_body = _process_call_body(body, cand_set, cand_list, fixups, logger)
        if new_body == body:
            return m.group(0)
        return f"add_schematic_symbol({new_body})"

    fixed = _CALL_RE.sub(_repl, dsl)
    return fixed, fixups
