from pathlib import Path
from aorus_rag.data import load_evidence
from aorus_rag.chunking import chunk_record, chunk_records, split_footnotes, windows
from aorus_rag.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_evidence(ROOT / "data/official_snapshot.json")
BY_FIELD = {(d.variant, d.field): d for d in DOCS}


def test_footnotes_are_separated_from_spec_body():
    body, notes = split_footnotes(BY_FIELD[("ALL", "storage")].value)
    assert body.endswith("M.2 SSD")
    assert len(notes) == 2 and notes[0].startswith("The storage capacity")


def test_star_inside_value_is_not_a_footnote():
    body, notes = split_footnotes(BY_FIELD[("ALL", "memory")].value)
    assert "SO-DIMM" in body and notes == []
    body, notes = split_footnotes(BY_FIELD[("BZH", "gpu")].value)
    assert "Dynamic Boost" in body and notes == ["May vary by scenario"]


def test_port_list_is_split_into_items_with_label_header():
    chunks = chunk_record(BY_FIELD[("ALL", "ports_left")])
    bodies = [c.body for c in chunks]
    assert "1 x HDMI 2.1" in bodies
    assert all("左側連接埠" in c.text for c in chunks)


def test_chunks_never_cross_records_or_skus():
    for c in chunk_records(DOCS):
        assert c.cid.startswith(c.parent.eid + "#")
        if c.parent.field == "gpu":
            assert c.parent.variant in c.text


def test_windows_overlap_and_bound_length():
    text = " ".join(f"word{i}" for i in range(80))
    parts = windows(text, 60, 15)
    assert len(parts) > 1 and all(len(p) <= 60 for p in parts)
    assert parts[0].split()[-1] in parts[1]


def test_item_chunk_wins_and_pools_to_parent():
    hit = Retriever(DOCS).search("HDMI 版本")[0]
    assert hit.doc.field == "ports_left" and hit.chunk_id.startswith(hit.doc.eid)


def test_new_official_fields_are_retrievable():
    r = Retriever(DOCS)
    for q, field in [("有沒有背光鍵盤", "keyboard"), ("作業系統是什麼", "os"),
                     ("喇叭音效如何", "audio"), ("Does it support TPM?", "security"),
                     ("How heavy is it?", "weight")]:
        assert r.search(q)[0].doc.field == field, q


def test_vram_question_routes_to_gpu_not_system_ram():
    r = Retriever(DOCS)
    hit = r.search("BXH 的顯示記憶體多大？")[0]
    assert hit.doc.field == "gpu" and hit.doc.variant == "BXH"
    assert r.search("記憶體最大可以裝多少？")[0].doc.field == "memory"
