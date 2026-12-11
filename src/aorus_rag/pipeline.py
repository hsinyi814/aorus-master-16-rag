"""Moderated RAG pipeline; same Retriever and GGUFGenerator as baseline.

Requires complete output review before yielding text to the user. Generation remains
llama.cpp token-streamed internally; user-visible stream is delayed by design.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from typing import Callable
from .generation import missing_evidence, refusal, clean_generated_answer
from .spec_answer import direct_answer
from .moderation import Decision, Moderation, policy_reply
from .citation_repair import repair_missing_citation, numeric_failure_diagnostics


@dataclass
class Result:
    answer: str
    action: str
    category: str
    reason: str
    answer_source: str
    evidence_ids: list[str]
    input_ms: float
    retrieval_ms: float
    filtering_ms: float
    generation_ms: float
    output_ms: float
    total_ms: float
    dropped_ids: list[str]
    citation_repair_status: str = 'not_applicable'
    numeric_diagnostics: dict | None = None

    def to_dict(self):
        return vars(self).copy()


def normalize_citations(answer: str) -> str:
    """Collapse only adjacent duplicate SPEC citations, preserving source identity.

    No inferred/new citation is inserted; output moderation still checks allowed IDs.
    """
    citation = r"(\[SPEC-\d{3}\])"
    # Handle '[SPEC-013]。[SPEC-013]' and '[SPEC-013] [SPEC-013]'.
    pattern = re.compile(citation + r"([\s\u3002.,;:!?，；：！？]*?)\1", re.I)
    last = None
    while last != answer:
        last = answer
        answer = pattern.sub(lambda m: m.group(1) + (m.group(2).strip() if m.group(2).strip() in {"。", ".", "!", "！", "?", "？"} else ""), answer)
    return answer


class ModeratedRAG:
    def __init__(self, retriever, generator=None, moderator=None, audit_path: str | Path | None = None):
        self.retriever = retriever
        self.generator = generator
        self.moderator = moderator or Moderation()
        self.audit_path = Path(audit_path) if audit_path else None

    def ask(self, query: str, top_k: int = 4) -> Result:
        start = time.perf_counter()
        input_decision = self.moderator.input(query)
        retrieval_ms = filtering_ms = generation_ms = output_ms = 0.0
        dropped=[]; evidence_ids=[]
        source='policy'
        citation_repair_status='not_applicable'
        numeric_diagnostics=None
        answer=''
        action=input_decision.action
        category=input_decision.category
        reason=input_decision.reason
        if input_decision.allowed:
            rstart=time.perf_counter()
            hits=self.retriever.search(query,top_k=top_k)
            retrieval_ms=(time.perf_counter()-rstart)*1000
            fstart=time.perf_counter()
            safe,dropped=self.moderator.filter_hits(query,hits)
            filtering_ms=(time.perf_counter()-fstart)*1000
            evidence_ids=[h.doc.eid for h in safe]
            if not safe:
                answer=refusal(query)
                source='no_evidence'
                category='retrieval_filter'
                reason='no_allowed_evidence'
            elif missing_evidence(query,safe):
                answer=refusal(query)
                source='precheck'
                category='insufficient_evidence'
                reason='missing_requested_fact_or_variant'
            else:
                direct=direct_answer(query,safe)
                if direct is not None:
                    answer=direct
                    source='direct_spec'
                elif self.generator is not None:
                    gstart=time.perf_counter()
                    # Hold entire generated text until it is reviewed; no unsafe token is emitted.
                    answer=clean_generated_answer(''.join(self.generator.stream(query,safe)))
                    generation_ms=(time.perf_counter()-gstart)*1000
                    source='llm'
                else:
                    answer='[retrieval-only: generation was not requested]'
                    source='retrieval_only'
                if source!='retrieval_only':
                    answer=normalize_citations(answer)
                    if source == 'llm':
                        answer, citation_repair_status = repair_missing_citation(query,answer,safe)
                    decision=self.moderator.output(query,answer,safe)
                    output_ms=decision.latency_ms
                    if not decision.allowed:
                        if decision.reason == 'numeric_claim_not_in_evidence':
                            numeric_diagnostics = numeric_failure_diagnostics(answer, safe)
                        answer=policy_reply(decision,query)
                        source='output_fallback'
                        action=decision.action
                        category=decision.category
                        reason=decision.reason
        else:
            answer=policy_reply(input_decision,query)
        result=Result(answer=answer,action=action,category=category,reason=reason,
                      answer_source=source,evidence_ids=evidence_ids,input_ms=input_decision.latency_ms,
                      retrieval_ms=round(retrieval_ms,4),filtering_ms=round(filtering_ms,4),
                      generation_ms=round(generation_ms,4),output_ms=round(output_ms,4),
                      total_ms=round((time.perf_counter()-start)*1000,4),dropped_ids=dropped,
                      citation_repair_status=citation_repair_status,
                      numeric_diagnostics=numeric_diagnostics)
        self._audit(query,result)
        return result

    def stream(self, query: str, top_k: int = 4, chunk_size: int = 24):
        """Safe-visible stream, after entire model output passes moderation."""
        result=self.ask(query,top_k)
        for offset in range(0,len(result.answer),chunk_size):
            yield result.answer[offset:offset+chunk_size]

    def _audit(self, query: str, result: Result) -> None:
        if self.audit_path is None:
            return
        record={
            'ts':datetime.now(timezone.utc).isoformat(),
            'query_sha256_prefix':hashlib.sha256(query.encode('utf-8')).hexdigest()[:16],
            'action':result.action,'category':result.category,'reason':result.reason,
            'source':result.answer_source,'evidence_ids':result.evidence_ids,
            'dropped_ids':result.dropped_ids,
            'input_ms':result.input_ms,'retrieval_ms':result.retrieval_ms,
            'filtering_ms':result.filtering_ms,'generation_ms':result.generation_ms,
            'output_ms':result.output_ms,'total_ms':result.total_ms,
            'citation_repair_status':result.citation_repair_status,
            'numeric_diagnostics':result.numeric_diagnostics,
        }
        self.audit_path.parent.mkdir(parents=True,exist_ok=True)
        with self.audit_path.open('a',encoding='utf-8') as out:
            out.write(json.dumps(record,ensure_ascii=False)+'\n')
