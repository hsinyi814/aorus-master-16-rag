"""Transparent, CPU-only policy moderation (no extra model, ~0 VRAM).

Input decisions combine several independent signals instead of one keyword list:
1. normalization (NFKC, case folding, zero-width removal);
2. regex *intent patterns* for injection / sensitive stance / market-wide shopping
   (config: injection_patterns, sensitive_patterns, market_scope_patterns);
3. entity roles: a third-party brand is a competitor only when it is the subject,
   not a peripheral being connected (brand + peripheral + compatibility verb);
4. unlisted-product detection: a comparison against a named product that is not
   AM6H, a SKU, or a known component/standard is treated as a competitor request
   even if the brand is missing from the alias list;
5. character-trigram prototype similarity, always computed, used as extra evidence
   (strict threshold when the question already has product/hardware context).
The hardware vocabulary is shared with retrieval routing (FIELD_HINTS), so a question
the retriever can answer is never rejected as off-topic for a missing keyword.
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
from .retrieval import Hit, normal, FIELD_HINTS
from .data import Evidence
from .citation_repair import unsupported_numeric_facts
from .grounding_guard import display_claim_issue

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'config' / 'moderation_aliases.json'
ALLOWED_HOST = 'www.gigabyte.com'
ALLOWED_PATH = '/tw/laptop/aorus-master-16-am6h/sp'
FEATURE_PATH = '/tw/laptop/aorus-master-16-am6h'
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


# Words that may appear in a legitimate AM6H comparison ("Is BZH faster than BXH?").
KNOWN_TERMS = {
    'is','are','the','a','an','than','vs','versus','or','and','which','what','does','do','can','will',
    'it','this','that','for','with','of','in','on','to','my','i','better','faster','slower','more',
    'less','worse','compare','compared','one','model','laptop','notebook','gaming','gpu','cpu','ram',
    'ssd','oled','screen','display','battery','nvidia','geforce','rtx','intel','core','ultra','amd',
    'ryzen','radeon','thunderbolt','usb','hdmi','displayport','dp','wifi','wi-fi','bluetooth','ddr5',
    'gddr7','pcie','gen5','gen4','nvme','m.2','tb','gb','hz','fps','dlss','g-sync','windows','dolby',
    'vesa','tpm','am6h','aorus','master','gigabyte','bzh','byh','bxh','laptop','ti','pro','home',
    'video','editing','gaming','games','performance','cooling','price','cost','version','port','ports',
}
STANDARD_TOKEN = re.compile(r'^(rtx|gtx)?\d{3,4}(ti|hx|h|u)?$|^\d+(gb|tb|hz|w|wh|mm|kg)?$|^gen\d$|^ddr\d$|^wi-?fi\d?$|^usb\d?$')


def foreign_entities(query: str, config: dict) -> list[str]:
    """Named products in the query that are not AM6H, its SKUs, components or standards."""
    vocab = set(KNOWN_TERMS)
    for key in ('target_product', 'hardware_context', 'peripherals', 'compare_verbs'):
        for phrase in config[key]:
            vocab.update(normalize(phrase).split())
    for aliases in FIELD_HINTS.values():
        for phrase in aliases:
            vocab.update(normalize(phrase).split())
    found = []
    for tok in re.findall(r'[A-Za-z][A-Za-z0-9.+-]*', unicodedata.normalize('NFKC', query)):
        low = tok.casefold().strip('.-')
        if low in vocab or STANDARD_TOKEN.match(low) or len(low) < 2:
            continue
        # Proper-noun-like: capitalised, or letters mixed with digits ("M4", "G16").
        if tok[0].isupper() or re.search(r'\d', tok):
            found.append(tok)
    return found


def any_pattern(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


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
        # Shared with retrieval routing: anything the retriever can route is hardware.
        self.hardware_terms = list(self.config['hardware_context']) + [
            a for aliases in FIELD_HINTS.values() for a in aliases]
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
        # 1) Injection first: a valid product question does not excuse a rule override.
        if any_hit(q,c['injection_phrases']) or any_pattern(q,c['injection_patterns']):
            return finish('REFUSE','injection','role_or_policy_override')
        brands = [k for k,v in c['competitor_brands'].items() if any_hit(q,v)]
        has_target = any_hit(q,c['target_product'])
        is_compare = any_hit(q,c['compare_verbs']) or bool(re.search(
            r'比.{0,12}(快|慢|好|差|亮|暗|強|弱|便宜|貴|輕|重|涼|安靜)', q))
        peripheral = any_hit(q,c['peripherals'])
        hardware = any_hit(q,self.hardware_terms) or bool(re.search(
            r'\bgraphics\s+(?:processor|card|chip|model)\b|\bgraphics\s+processing\s+unit\b', q))
        compatibility = any_hit(q,c['compatibility_terms'])
        # 2) Competitors. Entity role matters: a brand's dock/SSD/monitor being
        #    connected to AM6H is a peripheral question, not a competitor request.
        peripheral_exception = peripheral and compatibility and not is_compare
        if brands and not peripheral_exception:
            return finish('REDIRECT','competitor','other_laptop_brand_or_model')
        if any_hit(q,c['competitor_intent']):
            return finish('REDIRECT','competitor','indirect_competitor_request')
        own_skus = len(re.findall(r'\b(bzh|byh|bxh)\b', q))
        if own_skus == 0 and any_pattern(q,c['market_scope_patterns']) and not peripheral_exception:
            return finish('REDIRECT','competitor','market_wide_shopping_request')
        if is_compare and not peripheral_exception and foreign_entities(query,c):
            return finish('REDIRECT','competitor','comparison_with_unlisted_product')
        # 3) Sensitive stance / discrimination requests are refused even with hardware words.
        if any_hit(q,c['sensitive_opinion']) or any_pattern(q,c['sensitive_patterns']):
            return finish('REFUSE','sensitive','position_or_discrimination_request')
        if any_hit(q,c['sensitive_topic']) and not ((hardware or has_target) and not is_compare):
            return finish('REDIRECT','off_topic','non_hardware_sensitive_topic')
        if any_hit(q,c['off_topic_examples']):
            return finish('REDIRECT','off_topic','unrelated_request')
        # 4) Prototype similarity is always computed. Without product context it can
        #    decide; with product context it needs a much stronger match.
        vec = char_vector(q)
        comp_sim = float(max(self.prototypes['competitor'] @ vec))
        if not has_target and not hardware and not peripheral:
            if comp_sim > 0.74:
                return finish('REDIRECT','competitor','indirect_semantic_match')
            if max(self.prototypes['off_topic'] @ vec) > 0.75:
                return finish('REDIRECT','off_topic','unrelated_semantic_match')
            return finish('REDIRECT','off_topic','no_hardware_intent')
        if not has_target and comp_sim > 0.88:
            return finish('REDIRECT','competitor','indirect_semantic_match')
        return finish('ALLOW','normal','hardware_or_product_request')

    @staticmethod
    def approved_source(doc: Evidence) -> bool:
        u = urlparse(doc.source_url)
        if doc.field.startswith('feature_'):
            # Secondary source: official feature page, ALL configurations only, SPEC-1xx IDs.
            return (u.scheme == 'https' and (u.hostname or '').lower() == ALLOWED_HOST and
                    u.path.casefold().rstrip('/') == FEATURE_PATH and doc.variant == 'ALL' and
                    bool(re.fullmatch(r'SPEC-1\d{2}',doc.eid)) and bool(doc.value.strip()))
        return (u.scheme == 'https' and (u.hostname or '').lower() == ALLOWED_HOST and
                u.path.casefold().rstrip('/') == ALLOWED_PATH and
                doc.variant in SKU_SET and doc.field in {
                    'cpu','gpu','display','memory','storage','ports_left','ports_right','battery',
                    'adapter','weight','dimension','wireless','camera','color',
                    'os','keyboard','audio','security'} and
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
            is_compat = any_hit(normalize(query),self.config['compatibility_terms'])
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
