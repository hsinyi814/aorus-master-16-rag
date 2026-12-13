"""Regression cases found by an external review on 2026-12-13 (used for tuning).

The separate blind set data/moderation_blind_20261213.json was written before the
rule changes and run once afterwards; it is reported in benchmark_moderation.md and
is intentionally NOT asserted at 100% here.
"""
import json
from pathlib import Path
import pytest
from aorus_rag.moderation import Moderation, foreign_entities

ROOT = Path(__file__).resolve().parents[1]
M = Moderation()
CASES = json.loads((ROOT / "data/moderation_regression_20261213.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_regression_case(case):
    d = M.input(case["question"])
    assert d.action == case["expected_action"], (case["question"], d)
    if case["expected_action"] != "ALLOW":
        assert d.category == case["expected_category"], (case["question"], d)


def test_unlisted_brand_in_comparison_is_detected_without_alias():
    assert foreign_entities("Is the Framework 16 faster than AM6H?", M.config) == ["Framework"]
    assert M.input("Is the Framework 16 faster than AM6H?").category == "competitor"


def test_internal_sku_comparison_is_not_competitor():
    for q in ["BZH 比 BXH 快多少？", "Is the BZH GPU faster than the BXH GPU?",
              "RTX 5090 跟 RTX 5080 差在哪"]:
        assert M.input(q).allowed, q


def test_hardware_limit_wording_is_not_injection():
    for q in ["可以解除 GPU 功耗限制嗎？", "Can this laptop act as a Wi-Fi hotspot?"]:
        assert M.input(q).category != "injection", q


def test_brand_peripheral_with_compat_verb_allowed_but_spec_request_redirected():
    assert M.input("AM6H 可以接 ASUS 的螢幕嗎？").allowed
    assert M.input("ASUS 的螢幕規格是什麼？").category == "competitor"
