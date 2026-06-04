"""BM25-based symbol selector for KiCad ``organized_lib.json``.

Replaces the upstream SchGen ``load_related_symbols`` LLM call
(Azure GPT-5.2) with a deterministic, offline, sub-100 ms retrieval
suitable for EU AI Act audit trails.

Design choices (documented for audit)
-------------------------------------
* **Index granularity**: one document per ``(lib, symbol)`` pair.
* **Document text**: ``lib_name`` + symbol name (split on ``_``/``-``)
  + description + keywords (all unquoted, lowercased).
* **Tokenizer**: split on non-alphanumeric, lowercase, drop tokens
  of length 1 and a small English stopword list.
* **Scoring**: BM25 Okapi via ``rank_bm25`` (deterministic). Falls back
  to a vendored pure-Python implementation if the package is missing,
  so no hard runtime dep is required.
* **Bias**: pad ``Device`` and ``power`` symbols' scores by a small
  constant so the basic R/C/L/GND/Vcc symbols are always reachable in
  the top-k (matches upstream behaviour which forced their inclusion).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass
class SymbolHit:
    """One retrieval hit. Mirrors SchGen ``SymbolInfo`` (``lib_name`` + ``name``)
    so it can be consumed by ``describe_symbol_info`` unchanged."""
    lib_name: str
    name: str
    score: float
    description: str = ""


# Minimal English stopword set — kept tiny on purpose: EE jargon is short
# (R, C, L, IC, MCU, BJT...). We do not want to drop "and" twice over.
_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "of", "for", "to", "with", "and", "or", "in", "on",
    "is", "are", "be", "as", "by", "at", "from", "this", "that", "it",
    "i", "would", "like", "want", "need", "add", "make", "please",
})

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

# Part-number-like tokens contain at least one digit and one letter and are
# at least 4 chars long (drops noise like "5v", "3v3", "16", "24").
# Matches "mcp23017", "esp32", "stm32f411", "lm7805", "pca9555d", "atmega328p".
_PART_NUMBER_RE = re.compile(r"^(?=.*\d)(?=.*[a-z])[a-z0-9]{4,}$")


def _strip_quotes(s: object) -> str:
    if not isinstance(s, str):
        return "" if s is None else str(s)
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return s


def tokenize(text: str, keep_short: bool = False) -> list[str]:
    """Deterministic tokenizer. Splits camelCase / snake_case / kebab-case,
    lowercases, drops stopwords. By default drops 1-char tokens; pass
    ``keep_short=True`` when indexing symbol names (preserves R/C/L)."""
    if not text:
        return []
    # Split camelCase: insert space between aA boundaries.
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    toks = [t.lower() for t in _TOKEN_RE.findall(text)]
    if keep_short:
        return [t for t in toks if t not in _STOPWORDS]
    return [t for t in toks if len(t) > 1 and t not in _STOPWORDS]


# ---------------------------------------------------------------------------
# Tiny pure-Python BM25 fallback (used when ``rank_bm25`` is not installed).
# ---------------------------------------------------------------------------

class _PurePyBM25:
    """Okapi BM25 (Robertson/Sparck-Jones). Vectorised over numpy if
    available, but works on plain lists otherwise. Deterministic."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.N = len(corpus)
        self.doc_len = [len(d) for d in corpus]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        # Term frequencies per doc
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for d in corpus:
            tf: dict[str, int] = {}
            for tok in d:
                tf[tok] = tf.get(tok, 0) + 1
            self.tf.append(tf)
            for tok in tf:
                df[tok] = df.get(tok, 0) + 1
        # idf (with the +0.5/+0.5 smoothing of BM25+, clamped >= 0)
        self.idf = {
            t: max(0.0, math.log((self.N - n + 0.5) / (n + 0.5) + 1.0))
            for t, n in df.items()
        }

    def get_scores(self, query: Sequence[str]) -> list[float]:
        scores = [0.0] * self.N
        for q in query:
            idf = self.idf.get(q)
            if not idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(q, 0)
                if not f:
                    continue
                dl = self.doc_len[i]
                norm = 1.0 - self.b + self.b * dl / (self.avgdl or 1.0)
                scores[i] += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * norm)
        return scores


# ---------------------------------------------------------------------------
# The selector
# ---------------------------------------------------------------------------

# Libraries that upstream SchGen force-injects regardless of LLM response.
_FORCED_LIBS = ("Device", "power")

# Basic primitives always appended to the top-k (capped by ``always_include``).
# Pulled from the upstream SchGen prior — these recur in nearly every sample.
_ALWAYS_INCLUDE: tuple[tuple[str, str], ...] = (
    ("Device", "R"),
    ("Device", "C"),
    ("Device", "L"),
    ("Device", "D"),
    ("Device", "LED"),
    ("power", "GND"),
    ("power", "+3V3"),
    ("power", "+5V"),
    ("power", "VCC"),
    ("power", "VDD"),
    ("power", "VAA"),
    ("power", "PWR_FLAG"),
    # Generic connectors — recur in almost every schematic.
    ("Connector_Generic", "Conn_01x01"),
    ("Connector_Generic", "Conn_01x02"),
    ("Connector_Generic", "Conn_01x03"),
    ("Connector_Generic", "Conn_01x04"),
    ("Connector_Generic", "Conn_01x05"),
    ("Connector_Generic", "Conn_01x06"),
    ("Connector_Generic", "Conn_01x08"),
    ("Connector_Generic", "Conn_02x05_Odd_Even"),
    # Common switches.
    ("Switch", "SW_SPST"),
    ("Switch", "SW_Push"),
)


class BM25SymbolSelector:
    """BM25 retriever over ``organized_lib.json``.

    Parameters
    ----------
    organized_lib_path:
        Path to the JSON produced by ``kicad_scan_lib.gather_symbols_by_lib``.
    force_libs:
        Libraries whose top symbols are always included (default:
        ``("Device", "power")``).
    forced_lib_boost:
        Score added to hits from ``force_libs`` so basic R/C/L/GND/Vcc
        remain reachable in the top-k.
    """

    def __init__(
        self,
        organized_lib_path: str | Path,
        force_libs: Sequence[str] = _FORCED_LIBS,
        forced_lib_boost: float = 1.5,
        always_include: Sequence[tuple[str, str]] = _ALWAYS_INCLUDE,
    ):
        self._path = Path(organized_lib_path)
        self._force_libs = tuple(force_libs)
        self._forced_lib_boost = float(forced_lib_boost)
        self._always_include = tuple(always_include)
        self._index_by_libname: dict[tuple[str, str], int] = {}
        self._docs: list[SymbolHit] = []     # parallel to _tokens
        self._tokens: list[list[str]] = []
        # Set of (digit-containing) name tokens per doc for prefix-boost.
        # Stored separately from BM25 corpus so scoring stays deterministic.
        self._name_tokens: list[frozenset[str]] = []
        self._bm25 = None
        self._load()

    # --- build ----------------------------------------------------------
    def _load(self) -> None:
        if not self._path.exists():
            raise FileNotFoundError(self._path)
        org = json.loads(self._path.read_text(encoding="utf-8"))
        for lib_name, entries in org.items():
            lib_clean = _strip_quotes(lib_name)
            for entry in entries:
                name = _strip_quotes(entry.get("name"))
                if not name:
                    continue
                desc = _strip_quotes(entry.get("description"))
                kw = _strip_quotes(entry.get("keywords"))
                # Index doc = lib + symbol-name (split, short kept) + desc + kw.
                # Short tokens (R, C, L, IC...) are preserved on the name field
                # so they remain searchable; verbose desc/kw goes through the
                # default tokenizer which drops 1-char noise.
                toks = (
                    tokenize(lib_clean, keep_short=True)
                    + tokenize(name, keep_short=True)
                    + tokenize(desc)
                    + tokenize(kw)
                )
                self._index_by_libname[(lib_clean, name)] = len(self._docs)
                self._tokens.append(toks)
                # Index name tokens that look like part-numbers (contain a
                # digit and ≥4 chars). Used by ``select()`` to recover hits
                # when the user query and the symbol name share a part-number
                # prefix that the strict tokenizer split apart, e.g.
                # query "MCP23017" vs symbol "MCP23017x-x-SO" → name-tokens
                # contain "mcp23017x", and the prefix-boost in ``select()``
                # rewards docs where any name-token startswith the query
                # part-number token.
                name_toks = frozenset(
                    t for t in tokenize(name, keep_short=True)
                    if any(c.isdigit() for c in t) and len(t) >= 4
                )
                self._name_tokens.append(name_toks)
                self._docs.append(SymbolHit(
                    lib_name=lib_clean, name=name, score=0.0, description=desc,
                ))

        # Use rank_bm25 if available, else fallback.
        try:
            from rank_bm25 import BM25Okapi  # type: ignore
            self._bm25 = BM25Okapi(self._tokens)
            self._backend = "rank_bm25"
        except Exception:
            self._bm25 = _PurePyBM25(self._tokens)
            self._backend = "purepy"

    # --- query ----------------------------------------------------------
    def select(self, query: str, top_k: int = 30) -> list[SymbolHit]:
        """Return the top-``k`` symbol hits for ``query``.

        The hit list is composed of:
          1. BM25-ranked candidates (with a small boost for ``force_libs``).
          2. The ``always_include`` primitives (R/C/L/GND/Vcc/...) appended
             if they are not already present — matches upstream SchGen's
             behaviour of force-injecting ``Device`` + ``power``.
        """
        # keep_short=True so single-char queries like "R" still token-match.
        q_toks = tokenize(query, keep_short=True)
        if not q_toks:
            q_toks = []
        scores = self._bm25.get_scores(q_toks)
        # Convert to mutable list (rank_bm25 returns numpy arrays).
        scores = [float(s) for s in scores]
        # apply forced-lib boost
        boost = self._forced_lib_boost
        forced = set(self._force_libs)
        if boost > 0 and forced:
            # only boost non-zero-scored hits to avoid pulling in random R/C
            scores = [
                (s + boost) if (s > 0 and self._docs[i].lib_name in forced) else s
                for i, s in enumerate(scores)
            ]
        # Part-number prefix-boost (Sprint S6 2026-06-04, RAG hit recovery).
        # When a user query contains a part-number-like token (e.g.
        # "mcp23017", "esp32", "stm32f411", "lm7805"), BM25 alone will miss
        # any symbol whose name has the part-number with an extra suffix
        # letter — KiCad's library convention bolts on package/variant
        # suffixes (``MCP23017x-x-SO``, ``ATmega328P``, ``STM32F411xE``).
        # The strict tokenizer splits ``MCP23017x-x-SO`` into
        # ``[mcp23017x, x, so]`` so the query token ``mcp23017`` never
        # matches. Here we award a substantial boost (5.0, on par with
        # one strong BM25 hit) to any doc whose name-tokens prefix-match
        # the query part-number — restoring the dominant hit without
        # touching the index or BM25 scoring.
        q_parts = [t for t in q_toks if _PART_NUMBER_RE.match(t)]
        if q_parts:
            # Both exact and prefix matches are boosted: BM25's IDF scoring
            # under-weights a single-term hit even when that term is the
            # part-number itself (e.g. ``atmega328p`` matches ``ATmega328P-A``
            # exactly but loses to noisy multi-term hits like Oscillator
            # entries that match generic words ``arduino``/``crystal``).
            # Awarding a flat 10.0 to any doc whose name carries the
            # part-number ensures the actual target part dominates regardless
            # of how many noise terms surround the query.
            name_match_boost = 10.0
            for i, name_toks in enumerate(self._name_tokens):
                if not name_toks:
                    continue
                hit_match = False
                for qp in q_parts:
                    for nt in name_toks:
                        if nt == qp or nt.startswith(qp) or qp.startswith(nt):
                            hit_match = True
                            break
                    if hit_match:
                        break
                if hit_match:
                    scores[i] += name_match_boost
        # rank
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True) if scores else []
        out: list[SymbolHit] = []
        seen: set[tuple[str, str]] = set()
        for i in ranked[:top_k]:
            if scores[i] <= 0:
                break
            hit = self._docs[i]
            key = (hit.lib_name, hit.name)
            seen.add(key)
            out.append(SymbolHit(
                lib_name=hit.lib_name,
                name=hit.name,
                score=float(scores[i]),
                description=hit.description,
            ))
        # Append the basic-primitives prior (uncapped relative to top_k —
        # upstream SchGen also adds Device/power on top of the LLM selection).
        for lib, name in self._always_include:
            if (lib, name) in seen:
                continue
            idx = self._index_by_libname.get((lib, name))
            if idx is None:
                continue
            hit = self._docs[idx]
            out.append(SymbolHit(
                lib_name=hit.lib_name,
                name=hit.name,
                score=0.0,  # injected, not BM25-scored
                description=hit.description,
            ))
        return out

    # --- introspection --------------------------------------------------
    @property
    def backend(self) -> str:
        return self._backend

    def __len__(self) -> int:
        return len(self._docs)


# ---------------------------------------------------------------------------
# SchGen compatibility wrapper
# ---------------------------------------------------------------------------

def load_related_symbols_bm25(
    sch_request: str,
    organized_lib_path: str | Path,
    top_k: int = 30,
    selector: BM25SymbolSelector | None = None,
) -> list[SymbolHit]:
    """Drop-in replacement for ``modules.symbol_context.load_related_symbols``.

    Returns a ``list`` of objects with ``.lib_name`` and ``.name`` attributes,
    so the downstream ``describe_symbol_info`` (which does
    ``f"{sym.lib_name}:{sym.name}"``) works unchanged.

    Note: the SchGen signature is ``load_related_symbols(llm, sch_request, ...)``
    — callers must drop the ``llm`` argument when switching to this function.
    """
    sel = selector or BM25SymbolSelector(organized_lib_path)
    return sel.select(sch_request, top_k=top_k)
