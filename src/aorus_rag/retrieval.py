"""Retrieval: field routing + hashed char-ngram TF-IDF vector index over chunks.

Records are split by ``chunking.chunk_records``; chunk scores are max-pooled back
to their parent record (small-to-big), so the generator always sees whole records.
The vector index is a real cosine-similarity index, but a lexical one, NOT a trained
multilingual semantic encoder; FIELD_HINTS bridges Chinese/English field names.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import re
import unicodedata
import numpy as np
from .data import Evidence
from .chunking import Chunk, chunk_records

FIELD_HINTS = {
 "cpu": ["cpu", "processor", "處理器", "中央處理器", "核心"],
 "gpu": ["gpu", "graphics", "顯卡", "顯示晶片", "顯示卡", "rtx", "vram", "顯示記憶體", "顯存", "gddr7", "video memory"],
 "display": ["螢幕", "screen", "display", "解析度", "resolution", "刷新率", "hz", "oled"],
 "memory": ["ram", "memory", "記憶體", "ddr5", "so-dimm"],
 "storage": ["ssd", "storage", "儲存", "硬碟", "m.2", "pcie"],
 "ports_left": ["左邊", "左側", "left"],
 "ports_right": ["右邊", "右側", "right"],
 "battery": ["battery", "電池", "續航", "wh"],
 "adapter": ["adapter", "brick", "charger", "充電器", "變壓器", "電源供應器"],
 "weight": ["weight", "重量", "多重", "幾公斤", "heavy", "weigh", "kg"],
 "dimension": ["dimension", "尺寸", "長寬", "長寬高", "長度", "厚度", "機身大小"],
 "wireless": ["wifi", "wi-fi", "bluetooth", "藍牙", "網路", "lan"],
 "camera": ["webcam", "camera", "視訊", "鏡頭", "windows hello", "人臉"],
 "os": ["作業系統", "operating system", "windows 11", "win11", "windows 版本"],
 "keyboard": ["鍵盤", "keyboard", "背光", "backlit", "rgb", "鍵程", "key-travel", "n-key"],
 "audio": ["音效", "喇叭", "揚聲器", "speaker", "audio", "dolby atmos", "杜比全景聲", "麥克風", "microphone"],
 "security": ["安全", "security", "tpm", "ptt", "fingerprint", "指紋"],
 "color": ["顏色", "color", "colour", "配色"],
 # Feature-page (secondary) topics the specification table does not cover.
 "feature_thermal": ["散熱", "風扇", "解熱", "cooling", "thermal", "fan", "fans", "fan noise", "均熱板", "vapor chamber",
                     "windforce", "0db", "靜音", "噪音", "noise", "冰感", "icy touch", "溫度", "風道",
                     "冰霜扇", "扇葉", "frost fan", "降噪壁", "vortx", "housing", "鰭片"],
 "feature_gimate": ["gimate", "ai 助理", "ai 智慧", "ai 功能", "ai 夥伴", "ai 伙伴", "ai assistant", "大語言模型", "g-cell", "ai 散熱"],
 "feature_performance": ["dlss", "reflex", "max-q", "advanced optimus", "dds", "獨顯直連", "npu", "blackwell",
                         "光線追蹤", "ray tracing", "超頻", "overclock", "tensor"],
 "feature_sound": ["雙振", "喇叭配置", "音場", "sound design", "speaker design"],
 "feature_design": ["外觀", "設計風格", "logo", "投射燈", "nil", "浪潮黑", "design", "look like", "looks like",
                    "燈效", "rgb 燈", "奈米雷射"],
 "feature_productivity": ["快充", "充電多快", "充電速度", "fast charg", "charging speed", "多久充", "46 gbps",
                          "wi-fi 7 速度", "臉部辨識", "face recognition", "ir 鏡頭", "ir camera"],
}

# When a specification field is routed, its feature-page companion is retrieved too
# (spec first by score). Display is deliberately excluded: the spec record is complete
# and the feature page spells some certifications differently ("DCI-P3" vs "DCIP-3").
FEATURE_COMPANIONS = {"audio": "feature_sound", "battery": "feature_productivity",
                      "camera": "feature_productivity", "wireless": "feature_productivity"}


def normal(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def grams(text: str) -> list[str]:
    txt = re.sub(r"\s+", "", normal(text))
    seq = [txt[i:i+2] for i in range(max(0, len(txt)-1))]
    seq.extend(re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", normal(text)))
    return seq


def active_variant(query: str) -> str | None:
    vals = set(re.findall(r"\b(bzh|byh|bxh)\b", normal(query)))
    return next(iter(vals)).upper() if len(vals) == 1 else None


def alias_in(alias: str, q: str) -> bool:
    """Substring match, except short ASCII words must not touch other letters:
    "npu" must not fire inside "input", "fan" not inside "fantastic"; "99wh" still matches "wh"."""
    if alias.isascii() and alias.isalpha() and len(alias) <= 4:
        return re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", q) is not None
    return alias in q


def route_fields(query: str) -> list[str]:
    q = normal(query)
    hits = []
    for field, aliases in FIELD_HINTS.items():
        if any(alias_in(alias, q) for alias in aliases):
            hits.append(field)
    if "ports_left" in hits or "ports_right" in hits:
        if "ports_left" in hits and "ports_right" not in hits:
            return ["ports_left"]
        if "ports_right" in hits and "ports_left" not in hits:
            return ["ports_right"]
        hits = [x for x in hits if not x.startswith("ports_")] + ["ports_left", "ports_right"]
    # GPU memory (VRAM) is *not* system RAM.
    if "gpu" in hits and "memory" in hits and re.search(r"vram|顯示記憶體|顯存|gddr|video memory", q):
        hits.remove("memory")
    # Explicit adapter mass is *not* laptop mass.
    if "adapter" in hits and "weight" in hits:
        hits.remove("weight")
    return hits


@dataclass(frozen=True)
class Hit:
    doc: Evidence
    score: float
    chunk_id: str = ""   # best-matching chunk of this record (for audit/eval)
    excerpt: str = ""    # long feature-page records: only the most relevant chunks go to the LLM


class VectorSearch:
    def __init__(self, docs: list[Evidence], dimensions: int = 2048):
        self.docs = docs
        self.dimensions = dimensions
        counts = []
        doc_freq: dict[str, int] = {}
        for doc in docs:
            tokens = grams(doc.text)
            freq = {t: tokens.count(t) for t in set(tokens)}
            counts.append(freq)
            for token in freq:
                doc_freq[token] = doc_freq.get(token, 0) + 1
        self.idf = {token: math.log(1 + (len(docs) + 1)/(df + 1)) for token, df in doc_freq.items()}
        self.matrix = np.stack([self._vec(freq) for freq in counts]) if docs else np.zeros((0, dimensions), dtype=np.float32)

    def _bucket(self, token: str) -> int:
        return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big") % self.dimensions

    def _vec(self, freq: dict[str, int]) -> np.ndarray:
        arr = np.zeros(self.dimensions, dtype=np.float32)
        for token, n in freq.items():
            arr[self._bucket(token)] += (1 + math.log(n)) * self.idf.get(token, 1.0)
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 0 else arr

    def scores(self, query: str) -> np.ndarray:
        toks = grams(query)
        freq = {t: toks.count(t) for t in set(toks)}
        return self.matrix @ self._vec(freq)


class _ChunkText:
    """Adapter so VectorSearch can index chunks by their contextual text."""
    def __init__(self, chunk: Chunk):
        self.text = chunk.text


FOOTNOTE_WEIGHT = 0.5
EXCERPT_CHARS = 480     # max characters of a feature-page record sent to the LLM  # a disclaimer match should never outrank the spec body


class Retriever:
    def __init__(self, docs: list[Evidence]):
        self.docs = docs
        self.chunks = chunk_records(docs)
        self.index = VectorSearch([_ChunkText(c) for c in self.chunks])
        self._pos = {d.eid: i for i, d in enumerate(docs)}

    def record_scores(self, query: str, sims: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
        """Max-pool chunk similarities to one score per parent record."""
        sims = self.index.scores(query) if sims is None else sims
        best = np.zeros(len(self.docs), dtype=np.float32)
        best_cid = [""] * len(self.docs)
        for chunk, sim in zip(self.chunks, sims):
            sim = float(sim) * (FOOTNOTE_WEIGHT if chunk.kind == "footnote" else 1.0)
            i = self._pos[chunk.parent.eid]
            if sim > best[i]:
                best[i], best_cid[i] = sim, chunk.cid
        return best, best_cid

    def _excerpt(self, doc: Evidence, chunk_sims: np.ndarray, max_chars: int = EXCERPT_CHARS) -> str:
        """For long feature-page records, keep only the chunks most similar to the question.

        Specification records are short and always sent whole. A feature record can be
        ~1,200 characters; four of them would overflow the 2,048-token context. The
        selected chunks are put back in page order; with no lexical overlap at all the
        opening of the record is used.
        """
        if not doc.field.startswith("feature_") or len(doc.value) <= max_chars:
            return ""
        own = [(float(chunk_sims[k]), k, c) for k, c in enumerate(self.chunks)
               if c.parent.eid == doc.eid and c.kind == "spec"]
        picked, size = [], 0
        for sim, k, c in sorted(own, key=lambda x: (-x[0], x[1])):
            if any(c.body in p.body or p.body in c.body for _, _, p in picked):
                continue
            if size + len(c.body) > max_chars:
                continue
            picked.append((sim, k, c)); size += len(c.body) + 3
        if not picked:
            return doc.value[:max_chars]
        return " … ".join(c.body for _, _, c in sorted(picked, key=lambda x: x[1]))

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        variant = active_variant(query)
        fields = set(route_fields(query))
        fields |= {FEATURE_COMPANIONS[f] for f in list(fields) if f in FEATURE_COMPANIONS}
        candidates = []
        chunk_sims = self.index.scores(query)
        sims, cids = self.record_scores(query, chunk_sims)
        for i, doc in enumerate(self.docs):
            if doc.variant != "ALL" and (variant is None or doc.variant != variant):
                continue  # default: never guess a SKU or mix graphics configurations
            score = float(sims[i])
            if doc.field in fields:
                score += 1.0  # field routing overrides fuzzy vector near-matches
                if not doc.field.startswith("feature_"):
                    score += 0.05  # specification outranks feature-page marketing text
            if variant and doc.variant == variant:
                score += 0.12
            candidates.append(Hit(doc, score, cids[i], self._excerpt(doc, chunk_sims)))
        if fields:
            routed = [hit for hit in candidates if hit.doc.field in fields]
            if routed:
                return sorted(routed, key=lambda h: h.score, reverse=True)[:top_k]
        return sorted([h for h in candidates if h.score >= 0.15], key=lambda h: h.score, reverse=True)[:top_k]
