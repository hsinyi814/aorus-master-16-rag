"""Moderation edge cases: unlisted products, SKU comparisons, hardware wording, peripherals.

All development cases (data/moderation_dev.json) are asserted in test_moderation.py.
The blind set (data/moderation_blind.json) is reported, not asserted at 100%.
"""
from pathlib import Path
from aorus_rag.moderation import Moderation, foreign_entities

ROOT = Path(__file__).resolve().parents[1]
M = Moderation()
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
