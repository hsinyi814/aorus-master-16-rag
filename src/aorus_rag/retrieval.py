"""Simple original retrieval: explicit slots + independent hashed char-ngram vector index.

The lexical vector baseline avoids a heavyweight embedding runtime in the first milestone.
It is a true vector similarity index, but NOT a trained multilingual semantic encoder.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import re
import unicodedata
import numpy as np
from .data import Evidence

FIELD_HINTS = {
 "cpu": ["cpu", "processor", "處理器", "中央處理器", "核心"],
 "gpu": ["gpu", "graphics", "顯卡", "顯示晶片", "顯示卡", "rtx"],
 "display": ["螢幕", "screen", "display", "解析度", "resolution", "刷新率", "hz", "oled"],
 "memory": ["ram", "memory", "記憶體", "ddr5", "so-dimm"],
 "storage": ["ssd", "storage", "儲存", "硬碟", "m.2", "pcie"],
 "ports_left": ["左邊", "左側", "left"],
 "ports_right": ["右邊", "右側", "right"],
 "battery": ["battery", "電池", "wh"],
 "adapter": ["adapter", "brick", "charger", "充電器", "變壓器", "電源供應器"],
 "weight": ["weight", "重量", "多重", "kg"],
 "dimension": ["dimension", "尺寸", "長寬", "長寬高", "長度", "厚度", "機身大小"],
 "wireless": ["wifi", "wi-fi", "bluetooth", "藍牙", "網路", "lan"],
 "camera": ["webcam", "camera", "視訊", "鏡頭"],
}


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


def route_fields(query: str) -> list[str]:
    q = normal(query)
    hits = []
    for field, aliases in FIELD_HINTS.items():
        if any(alias in q for alias in aliases):
            hits.append(field)
    if "ports_left" in hits or "ports_right" in hits:
        if "ports_left" in hits and "ports_right" not in hits:
            return ["ports_left"]
        if "ports_right" in hits and "ports_left" not in hits:
            return ["ports_right"]
        hits = [x for x in hits if not x.startswith("ports_")] + ["ports_left", "ports_right"]
    # Explicit adapter mass is *not* laptop mass.
    if "adapter" in hits and "weight" in hits:
        hits.remove("weight")
    return hits


@dataclass(frozen=True)
class Hit:
    doc: Evidence
    score: float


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


class Retriever:
    def __init__(self, docs: list[Evidence]):
        self.docs = docs
        self.index = VectorSearch(docs)

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        variant = active_variant(query)
        fields = set(route_fields(query))
        candidates = []
        sims = self.index.scores(query)
        for i, doc in enumerate(self.docs):
            if doc.variant != "ALL" and (variant is None or doc.variant != variant):
                continue  # default: never guess a SKU or mix graphics configurations
            score = float(sims[i])
            if doc.field in fields:
                score += 1.0  # field routing overrides fuzzy vector near-matches
            if variant and doc.variant == variant:
                score += 0.12
            candidates.append(Hit(doc, score))
        if fields:
            routed = [hit for hit in candidates if hit.doc.field in fields]
            if routed:
                return sorted(routed, key=lambda h: h.score, reverse=True)[:top_k]
        return sorted([h for h in candidates if h.score >= 0.15], key=lambda h: h.score, reverse=True)[:top_k]
