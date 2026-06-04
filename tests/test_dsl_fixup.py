"""Tests for SchGen post-DSL lib_id fuzzy fix-up (sprint #65)."""
from __future__ import annotations

import logging

import pytest

from gateway.schgen.dsl_fixup import (
    _levenshtein,
    fixup_dsl_lib_ids,
    fuzzy_match_lib_id,
)


# ---------------------------------------------------------------------------
# fuzzy_match_lib_id
# ---------------------------------------------------------------------------


def test_exact_match():
    out = fuzzy_match_lib_id("Device", "R10K", ["Device:R10K", "Device:C"])
    assert out == ("Device", "R10K")


def test_prefix_match_corrects_stripped_suffix():
    out = fuzzy_match_lib_id(
        "Interface_Expansion", "MCP23017",
        ["Interface_Expansion:MCP23017x-x-SO", "Device:R"],
    )
    assert out == ("Interface_Expansion", "MCP23017x-x-SO")


def test_prefix_match_rejects_when_tail_too_long():
    out = fuzzy_match_lib_id(
        "Device", "LM", ["Device:LM7805ABCDEFGH", "Other:X"],
    )
    assert out is None  # ratio too low, tail too long


def test_short_emitted_name_skipped():
    assert fuzzy_match_lib_id("Device", "R", ["Device:R7"]) is None  # len <= 3


def test_levenshtein_close_match_typo():
    out = fuzzy_match_lib_id(
        "Regulator_Linear", "LM785",
        ["Regulator_Linear:LM7805", "Device:R"],
    )
    assert out == ("Regulator_Linear", "LM7805")


def test_far_match_returns_none():
    out = fuzzy_match_lib_id(
        "Random", "Symbol", ["Device:R", "Device:C"],
    )
    assert out is None


def test_wrong_library_rejected():
    # MCP23017 exists in Interface_Expansion only; emitted lib is wrong.
    out = fuzzy_match_lib_id(
        "Device", "MCP23017",
        ["Interface_Expansion:MCP23017x-x-SO"],
    )
    assert out is None


def test_empty_candidates_returns_none():
    assert fuzzy_match_lib_id("Device", "R10", []) is None


def test_levenshtein_basic():
    assert _levenshtein("kitten", "sitting") == 3
    assert _levenshtein("", "abc") == 3
    assert _levenshtein("abc", "abc") == 0


# ---------------------------------------------------------------------------
# fixup_dsl_lib_ids — kwarg form (canonical SchGen DSL)
# ---------------------------------------------------------------------------


def test_kwarg_prefix_fix_rewrites_call():
    dsl = (
        'add_schematic_symbol(symbol_lib="Interface_Expansion", '
        'symbol_name="MCP23017", pos_x=100, pos_y=100, reference="U1")'
    )
    candidates = ["Interface_Expansion:MCP23017x-x-SO", "Device:R"]
    fixed, fixups = fixup_dsl_lib_ids(dsl, candidates)
    assert 'symbol_name="MCP23017x-x-SO"' in fixed
    assert 'symbol_lib="Interface_Expansion"' in fixed  # lib untouched
    assert len(fixups) == 1
    assert fixups[0]["refdes"] == "U1"
    assert fixups[0]["emitted"] == "Interface_Expansion:MCP23017"
    assert fixups[0]["corrected"] == "Interface_Expansion:MCP23017x-x-SO"


def test_kwarg_exact_match_no_fixup():
    dsl = (
        'add_schematic_symbol(symbol_lib="Device", symbol_name="R", '
        'pos_x=100, pos_y=100, reference="R1")'
    )
    fixed, fixups = fixup_dsl_lib_ids(dsl, ["Device:R"])
    assert fixed == dsl
    assert fixups == []


def test_kwarg_multiple_calls_some_fixed():
    dsl = (
        'add_schematic_symbol(symbol_lib="Interface_Expansion", '
        'symbol_name="MCP23017", pos_x=0, pos_y=0, reference="U1")\n'
        'add_schematic_symbol(symbol_lib="Device", '
        'symbol_name="R", pos_x=10, pos_y=10, reference="R1")\n'
    )
    candidates = ["Interface_Expansion:MCP23017x-x-SO", "Device:R"]
    fixed, fixups = fixup_dsl_lib_ids(dsl, candidates)
    assert "MCP23017x-x-SO" in fixed
    assert 'symbol_name="R"' in fixed
    assert len(fixups) == 1
    assert fixups[0]["refdes"] == "U1"


def test_kwarg_lib_mismatch_left_alone():
    # Emitted lib is Device, candidate is in Interface_Expansion -> reject.
    dsl = (
        'add_schematic_symbol(symbol_lib="Device", '
        'symbol_name="MCP23017", pos_x=0, pos_y=0, reference="U1")'
    )
    candidates = ["Interface_Expansion:MCP23017x-x-SO"]
    fixed, fixups = fixup_dsl_lib_ids(dsl, candidates)
    assert fixed == dsl
    assert fixups == []


def test_kwarg_levenshtein_typo_rewritten():
    dsl = (
        'add_schematic_symbol(symbol_lib="Regulator_Linear", '
        'symbol_name="LM785", pos_x=0, pos_y=0, reference="U1")'
    )
    candidates = ["Regulator_Linear:LM7805", "Device:R"]
    fixed, fixups = fixup_dsl_lib_ids(dsl, candidates)
    assert 'symbol_name="LM7805"' in fixed
    assert len(fixups) == 1


def test_kwarg_logger_invoked(caplog):
    logger = logging.getLogger("schgen.test_fixup")
    dsl = (
        'add_schematic_symbol(symbol_lib="Interface_Expansion", '
        'symbol_name="MCP23017", pos_x=0, pos_y=0, reference="U1")'
    )
    candidates = ["Interface_Expansion:MCP23017x-x-SO"]
    with caplog.at_level(logging.WARNING, logger="schgen.test_fixup"):
        _, fixups = fixup_dsl_lib_ids(dsl, candidates, logger=logger)
    assert fixups
    assert any("lib_id_fuzzy_fix" in r.getMessage() for r in caplog.records)


def test_empty_dsl_returns_empty():
    fixed, fixups = fixup_dsl_lib_ids("", ["Device:R"])
    assert fixed == ""
    assert fixups == []


# ---------------------------------------------------------------------------
# fixup_dsl_lib_ids — positional fallback
# ---------------------------------------------------------------------------


def test_positional_prefix_fix():
    dsl = (
        'add_schematic_symbol("U1", "Interface_Expansion:MCP23017", 100, 100)'
    )
    candidates = ["Interface_Expansion:MCP23017x-x-SO", "Device:R"]
    fixed, fixups = fixup_dsl_lib_ids(dsl, candidates)
    assert "Interface_Expansion:MCP23017x-x-SO" in fixed
    assert len(fixups) == 1
    assert fixups[0]["refdes"] == "U1"


def test_positional_exact_no_fixup():
    dsl = 'add_schematic_symbol("R1", "Device:R", 100, 100)'
    fixed, fixups = fixup_dsl_lib_ids(dsl, ["Device:R"])
    assert fixed == dsl
    assert fixups == []
