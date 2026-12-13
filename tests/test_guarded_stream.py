from pathlib import Path
from aorus_rag.data import load_evidence
from aorus_rag.retrieval import Retriever
from aorus_rag.pipeline import ModeratedRAG, pop_sentences

ROOT = Path(__file__).resolve().parents[1]
RETRIEVER = Retriever(load_evidence(ROOT / "data/official_snapshot.json"))
Q = "AM6H 的螢幕有哪些特色？"   # reaches the LLM path (no direct answer)


class ScriptedGenerator:
    """Yields fixed tokens and records how many were consumed."""
    def __init__(self, tokens):
        self.tokens = tokens
        self.consumed = 0

    def stream(self, query, hits):
        for t in self.tokens:
            self.consumed += 1
            yield t


def run(tokens):
    gen = ScriptedGenerator(tokens)
    pipe = ModeratedRAG(RETRIEVER, gen)
    events = []
    for piece in pipe.stream(Q):
        events.append((gen.consumed, piece))
    return gen, pipe.last_result, events


def test_boundaries_ignore_decimal_points_and_keep_citations():
    done, rest = pop_sentences("支援 HDMI 2.1 與 5.4 GHz。[SPEC-005] 下一")
    assert done == ["支援 HDMI 2.1 與 5.4 GHz。[SPEC-005]"] and rest == " 下一"


def test_partial_citation_waits_for_more_tokens():
    assert pop_sentences("240Hz。[SPE") == ([], "240Hz。[SPE")


def test_first_sentence_is_visible_before_generation_finishes():
    tokens = ["螢幕為 OLED", "，240Hz", " [SPEC-002]。", "支援 Dolby", " Vision [SPEC-002]。"]
    gen, result, events = run(tokens)
    assert events[0][0] == 3            # released right after the 3rd token
    assert result.action == "ALLOW" and result.first_visible_ms is not None
    assert result.answer.count("[SPEC-002]") == 2


def test_uncited_number_from_one_routed_record_is_streamed_early_without_extra_tags():
    # Model cites only once, at the very end; the first sentence must not wait for it.
    tokens = ["螢幕更新率為 240Hz。", "亮度峰值 500nits。", "支援 G-SYNC [SPEC-002]。"]
    gen, result, events = run(tokens)
    assert result.action == "ALLOW"
    assert events[0][0] == 1 and "240Hz" in events[0][1]
    assert result.answer.count("[SPEC-002]") == 1      # no tag inserted per sentence


def test_one_long_sentence_is_released_clause_by_clause():
    # Real Qwen3-1.7B shape on RTX 3060: one ~200-char sentence, one citation at the end.
    tokens = ["AM6H 採用 16 吋 16:10 OLED WQXGA (2560×1600) 螢幕", "，更新率 240Hz",
              "、反應時間 1ms", "，峰值亮度 500nits", "，並支援 NVIDIA® G-SYNC® 與 Dolby Vision®",
              " [SPEC-002]。"]
    gen, result, events = run(tokens)
    assert result.action == "ALLOW"
    assert events[0][0] == 2                     # first clause shown after token 2 of 6
    assert len(events) >= 3
    assert result.answer.count("[SPEC-002]") == 1


def test_answer_without_any_citation_gets_one_at_the_end():
    _, result, _ = run(["螢幕更新率為 240Hz，", "峰值亮度 500nits。"])
    assert result.action == "ALLOW" and result.answer.rstrip().endswith("[SPEC-002]")


def test_comma_inside_number_is_not_a_clause_boundary():
    done, rest = pop_sentences("對比度為 1,000,000:1，色域 DCIP-3 100%", clause=True)
    assert done == ["對比度為 1,000,000:1，"] and rest == "色域 DCIP-3 100%"


def test_enumeration_comma_is_a_boundary_but_short_items_merge():
    done, rest = pop_sentences("支援 G-SYNC、低藍光、Dolby Vision 與 HDR", clause=True)
    assert done == ["支援 G-SYNC、低藍光、"] and rest == "Dolby Vision 與 HDR"


def test_short_clause_is_merged():
    done, _ = pop_sentences("是的，視訊鏡頭支援 Windows Hello。", clause=True)
    assert done == ["是的，視訊鏡頭支援 Windows Hello。"]


def test_uncited_number_without_single_source_is_held_until_cited():
    # 5090 and 99Wh come from different records, so repair is ambiguous: hold it.
    gen = ScriptedGenerator(["BZH 有 RTX 5090 和 99Wh 電池。", "[SPEC-013][SPEC-007] 其餘略。"])
    pipe = ModeratedRAG(RETRIEVER, gen)
    out = list(pipe.stream("BZH 的 GPU 和電池是什麼？"))
    assert pipe.last_result.action == "ALLOW"
    joined = "".join(out)
    assert "5090" in joined and joined.index("5090") < joined.index("[SPEC-013]")


def test_later_violation_stops_generation_and_appends_notice():
    tokens = ["螢幕為 OLED [SPEC-002]。", "比 ROG Zephyrus 更好", "。", "後面還有很多字。", "更多。"]
    gen, result, events = run(tokens)
    assert "OLED" in events[0][1]
    assert all("ROG" not in piece for _, piece in events)
    assert gen.consumed < len(tokens)     # llama.cpp generation stopped early
    assert result.reason == "competitor_detail_in_response"
    assert result.answer_source == "llm_stream_truncated"


def test_first_sentence_violation_returns_policy_fallback_only():
    _, result, events = run(["螢幕亮度 9999 nits [SPEC-002]。"])
    assert len(events) == 1 and "9999" not in events[0][1]
    assert result.answer_source == "output_fallback"


def test_unsupported_number_never_shown():
    _, result, _ = run(["螢幕為 OLED [SPEC-002]。", "售價 59999 元 [SPEC-002]。"])
    assert "59999" not in result.answer


def test_raw_record_echo_is_not_streamed():
    _, result, _ = run(["螢幕為 OLED [SPEC-002]。", "\nSource [SPEC-002] | Applies to: all"])
    assert "Source [" not in result.answer and "OLED" in result.answer


def test_real_rtx3060_display_answer_streams_item_by_item():
    # Verbatim Qwen3-1.7B output (2026-12-13, --moderation off), fed in small chunks.
    text = ('AM6H 的螢幕特色包括 16" 16:10 OLED WQXGA (2560×1600) 240Hz 超高刷新率、'
            'DCIP-3 100% 色域、500nits 亮度、1,000,000:1 黑色比、VESA DisplayHDR True Black 500、'
            'VESA ClearMR 10000、Pantone® Validated、低藍光、Dolby Vision®[SPEC-002]。')
    tokens = [text[i:i + 6] for i in range(0, len(text), 6)]
    gen, result, events = run(tokens)
    assert result.action == "ALLOW", result.reason
    assert result.answer == text
    assert len(events) >= 4
    assert events[0][0] < len(tokens) / 2        # first item visible in the first half
