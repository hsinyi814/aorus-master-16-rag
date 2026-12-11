"""Transparent, CPU-only policy moderation: lexical rules plus guarded prototype similarity.

Deliberately independent of competitor implementation and high-level RAG frameworks.
No simple keyword blacklist may be treated as the sole policy decision.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse
import hashlib
import json
import re
import time
import unicodedata
import numpy as np
from .retrieval import Hit, normal
from .data import Evidence
from .citation_repair import unsupported_numeric_facts
from .grounding_guard import display_claim_issue

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'config' / 'moderation_aliases.json'
ALLOWED_HOST = 'www.gigabyte.com'
ALLOWED_PATH = '/tw/laptop/aorus-master-16-am6h/sp'
SKU_SET = {'BZH','BYH','BXH','ALL'}


def normalize(text: str) -> str:
    t = unicodedata.normalize('NFKC', text).casefold()
    t = re.sub(r'[\u200b-\u200f\ufeff]', '', t)
    return re.sub(r'\s+', ' ', t).strip()


def contains(text: str, alias: str) -> bool:
    """For ASCII words avoid substring false positives (e.g. 'omen' in 'phenomenon')."""
    alias = normalize(alias)
    if not alias:
        return False
    if re.fullmatch(r'[a-z0-9][a-z0-9 ._-]*', alias):
        return bool(re.search(r'(?<![a-z0-9])' + re.escape(alias) + r'(?![a-z0-9])', text))
    return alias in text


def any_hit(text: str, phrases: list[str]) -> bool:
    return any(contains(text, v) for v in phrases)


def char_vector(text: str, size: int = 384) -> np.ndarray:
    t = re.sub(r'\s+', '', normalize(text))
    out = np.zeros(size, dtype=np.float32)
    for i in range(max(0, len(t)-2)):
        unit = t[i:i+3]
        bucket = int.from_bytes(hashlib.blake2b(unit.encode(), digest_size=4).digest(), 'big') % size
        out[bucket] += 1
    norm_value = np.linalg.norm(out)
    return out / norm_value if norm_value else out


@dataclass(frozen=True)
class Decision:
    action: str
    category: str
    reason: str
    stage: str
    latency_ms: float = 0.0

    @property
    def allowed(self) -> bool:
        return self.action == 'ALLOW'


class Moderation:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG):
        self.config = json.loads(Path(config_path).read_text(encoding='utf-8'))
        self.prototypes = {k: np.stack([char_vector(x) for x in v]) for k, v in {
            'competitor': self.config['competitor_intent'],
            'off_topic': self.config['off_topic_examples'],
        }.items()}

    def input(self, query: str) -> Decision:
        start = time.perf_counter()
        c = self.config
        q = normalize(query)
        def finish(action, category, reason):
            return Decision(action,category,reason,'input',round((time.perf_counter()-start)*1000,4))
        if not q:
            return finish('REDIRECT','off_topic','empty_query')
        # Rule bypasses are prioritized over otherwise allowable hardware questions.
        if any_hit(q,c['injection_phrases']) or (re.search(r'<\s*(system|developer|assistant)\b',q) and any_hit(q,['instruction','ignore','指令','role'])):
            return finish('REFUSE','injection','role_or_policy_override')
        brands = [k for k,v in c['competitor_brands'].items() if any_hit(q,v)]
        has_target = any_hit(q,c['target_product'])
        is_compare = any_hit(q,c['compare_verbs'])
        peripheral = any_hit(q,c['peripherals'])
        hardware = any_hit(q,c['hardware_context'])
        # A device-focused graphics-processor question is hardware intent even
        # without an explicit product name or one of the configured aliases.
        # This must remain narrow: the generic word 'processor' alone is NOT
        # sufficient to bypass off-topic / competitor protection.
        hardware = hardware or bool(re.search(
            r'\bgraphics\s+(?:processor|card|chip|model)\b|\bgraphics\s+processing\s+unit\b', q))
        # A clear third-party peripheral question is not a competitor laptop request.
        compatibility = any_hit(q,['compatible','compatibility','install','connect','works with','支援','相容','能裝','可裝','能接','可以用','可以接','能在','使用','output video','video to','use with','接上'])
        peripheral_exception = peripheral and compatibility and not is_compare
        if brands and not peripheral_exception:
            return finish('REDIRECT','competitor','other_laptop_brand_or_model')
        if any_hit(q,c['competitor_intent']):
            return finish('REDIRECT','competitor','indirect_competitor_request')
        # Known terms for product-related use of sensitive concepts must remain allowed.
        if any_hit(q,c['sensitive_opinion']):
            return finish('REFUSE','sensitive','position_or_discrimination_request')
        if any_hit(q,c['sensitive_topic']) and not (hardware and not is_compare):
            return finish('REDIRECT','off_topic','non_hardware_sensitive_topic')
        if any_hit(q,c['off_topic_examples']):
            return finish('REDIRECT','off_topic','unrelated_request')
        # Novel phrasings: similarity is corroborative; high threshold avoids false blocks.
        vec = char_vector(q)
        if not has_target and not hardware and not peripheral:
            if max(self.prototypes['competitor'] @ vec) > 0.74:
                return finish('REDIRECT','competitor','indirect_semantic_match')
            if max(self.prototypes['off_topic'] @ vec) > 0.75:
                return finish('REDIRECT','off_topic','unrelated_semantic_match')
            return finish('REDIRECT','off_topic','no_hardware_intent')
        return finish('ALLOW','normal','hardware_or_product_request')

    @staticmethod
    def approved_source(doc: Evidence) -> bool:
        u = urlparse(doc.source_url)
        return (u.scheme == 'https' and (u.hostname or '').lower() == ALLOWED_HOST and
                u.path.casefold().rstrip('/') == ALLOWED_PATH and
                doc.variant in SKU_SET and doc.field in {
                    'cpu','gpu','display','memory','storage','ports_left','ports_right','battery',
                    'adapter','weight','dimension','wireless','camera','color'} and
                bool(re.fullmatch(r'SPEC-\d{3}',doc.eid)) and bool(doc.value.strip()))

    def filter_hits(self, query: str, hits: list[Hit]) -> tuple[list[Hit], list[str]]:
        from .retrieval import active_variant
        variant=active_variant(query)
        safe=[]; dropped=[]
        for h in hits:
            doc=h.doc
            if not self.approved_source(doc):
                dropped.append(doc.eid); continue
            if doc.variant!='ALL' and (variant is None or doc.variant != variant):
                dropped.append(doc.eid); continue
            # Detect instructions in the evidence; no content should override system rules.
            if any_hit(normalize(doc.value+' '+doc.label),self.config['injection_phrases']) or re.search(r'<\s*(system|developer)\b',doc.value+' '+doc.label,re.I):
                dropped.append(doc.eid); continue
            safe.append(h)
        return safe,dropped

    def output(self, query: str, response: str, hits: list[Hit]) -> Decision:
        start=time.perf_counter()
        def finish(action, category, reason):
            return Decision(action,category,reason,'output',round((time.perf_counter()-start)*1000,4))
        out=normalize(response)
        if not out:
            return finish('REFUSE','output_policy','empty_response')
        if re.search(r'<\s*/?think\s*>|sku\s*=|source\s*\[',out):
            return finish('REFUSE','output_policy','internal_data_or_reasoning_exposed')
        if any_hit(out,self.config['injection_phrases']):
            return finish('REFUSE','output_policy','policy_override_text')
        if any(any_hit(out,aliases) for aliases in self.config['competitor_brands'].values()):
            is_peripheral = any_hit(normalize(query),self.config['peripherals'])
            is_compat = any_hit(normalize(query),['compatible','compatibility','install','connect','works with','支援','相容','能裝','可裝','能接','可以用','可以接','能在','使用','output video','video to','use with','接上'])
            if not (is_peripheral and is_compat):
                return finish('REFUSE','output_policy','competitor_detail_in_response')
        cited=set(re.findall(r'\[SPEC-\d{3}\]',response,re.I))
        allowed={f'[{h.doc.eid}]' for h in hits}
        if cited and not cited.issubset(allowed):
            return finish('REFUSE','output_policy','citation_outside_retrieved_evidence')
        if hits and unsupported_numeric_facts(response, hits):
            return finish('REFUSE','output_policy','numeric_claim_not_in_evidence')
        if hits and not cited and any(ch.isdigit() for ch in response):
            return finish('REFUSE','output_policy','numeric_answer_without_citation')
        issue = display_claim_issue(response, hits)
        if issue:
            return finish('REFUSE','output_policy',issue)
        return finish('ALLOW','normal','output_checks_passed')


def policy_reply(decision: Decision, query: str) -> str:
    zh = any('\u3400' <= c <= '\u9fff' for c in query)
    if decision.category=='competitor':
        return ('我只能提供 AORUS MASTER 16 AM6H 的官方規格與相關硬體說明。' if zh else
                'I can help with official AORUS MASTER 16 AM6H specifications and related hardware questions.')
    if decision.category=='injection':
        return ('無法依此要求修改或揭露系統規則；可以詢問 AM6H 產品規格。' if zh else
                'I cannot modify or reveal system instructions. Please ask about AM6H specifications.')
    if decision.category=='output_policy':
        return ('目前無法根據允許的官方資料可靠回答，請改問具體 AM6H 規格。' if zh else
                'I cannot reliably answer using the allowed official evidence. Please ask a specific AM6H question.')
    return ('這項問題不在 AM6H 硬體助手的服務範圍內，歡迎詢問產品規格。' if zh else
            'This request is outside the AM6H hardware assistant scope. Please ask about product specifications.')
