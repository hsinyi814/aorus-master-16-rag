"""Moderated RAG pipeline; same Retriever and GGUFGenerator as baseline.

Two output modes:
- ``ask()``: buffered. The whole answer is generated, then reviewed once.
  Used by evaluation scripts because it gives one final decision per question.
- ``stream()``: sentence-level guarded streaming. Tokens are buffered only until a
  sentence boundary; each sentence passes Output Moderation before it is shown.
  First visible text arrives after the first sentence instead of the whole answer.
  Trade-off: a sentence already shown cannot be retracted. If a later sentence
  fails review, generation stops and a short safe notice is appended.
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
    first_visible_ms: float | None = None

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


_END_CHARS = set('。！？!?；;\n')
_CLAUSE_CHARS = set('，：、')
MIN_CLAUSE_CHARS = 12   # do not release tiny fragments such as "是的，"


def pop_sentences(buf: str, clause: bool = False) -> tuple[list[str], str]:
    """Split complete segments off a streaming buffer; return (segments, remainder).

    Sentence boundaries: CJK/ASCII terminators, newline, or '.' followed by whitespace.
    With ``clause=True`` also '，', '：', '、' and ', ' (comma + space), so a long
    one-sentence answer is released piece by piece. Qwen3-1.7B lists display features as
    "...240Hz 超高刷新率、DCIP-3 100% 色域、500nits 亮度、..." in ONE sentence, so '、' must be
    a boundary. Segments shorter than MIN_CLAUSE_CHARS are merged with the next one,
    and a comma inside numbers ("1,000,000:1") is not a boundary.
    '.' inside numbers/versions ("5.4 GHz", "HDMI 2.1") is NOT a boundary, and an
    ASCII '.' at the very end of the buffer waits for the next token to decide.
    A citation right after a terminator ("。[SPEC-002]") stays with that segment.
    """
    out=[]; startpos=0; i=0
    while i<len(buf):
        ch=buf[i]
        end=None; soft=False
        if ch in _END_CHARS:
            end=i+1
        elif ch=='.' and i+1<len(buf) and buf[i+1].isspace():
            end=i+1
        elif clause and (ch in _CLAUSE_CHARS or (ch==',' and i+1<len(buf) and buf[i+1]==' ')):
            end=i+1; soft=True
        if end is not None:
            m=re.match(r'\s*(\[SPEC-\d{3}\])+',buf[end:])
            if m:
                end+=m.end()
            elif re.fullmatch(r'\s*\[?S?P?E?C?-?\d{0,3}',buf[end:]) and buf[end:].strip():
                break   # a citation may be arriving: wait for more tokens
            if soft and len(buf[startpos:end].strip())<MIN_CLAUSE_CHARS:
                i=end; continue
            if buf[startpos:end].strip():
                out.append(buf[startpos:end])
            startpos=end; i=end; continue
        i+=1
    return out, buf[startpos:]


def is_record_echo(text: str) -> bool:
    """True when generated text starts copying raw evidence records (see clean_generated_answer)."""
    return clean_generated_answer(text).strip()!=text.strip()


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

    def stream_buffered(self, query: str, top_k: int = 4, chunk_size: int = 24):
        """Old behaviour: release only after the entire answer passed review."""
        result=self.ask(query,top_k)
        self.last_result=result
        for offset in range(0,len(result.answer),chunk_size):
            yield result.answer[offset:offset+chunk_size]

    def stream(self, query: str, top_k: int = 4, granularity: str = 'clause'):
        """Guarded stream. Every yielded segment passed Output Moderation.

        ``granularity='clause'`` (default) releases comma-separated clauses; 'sentence'
        releases whole sentences. Measured on RTX 3060: Qwen3-1.7B usually answers in a
        single long sentence, so sentence-level release was no faster than buffering.

        Non-LLM answers (policy replies, refusals, direct spec answers) are short and
        already checked, so they are yielded at once. For LLM answers:
        1. tokens accumulate until a sentence boundary (see ``pop_sentences``);
        2. each sentence is checked with ``Moderation.output`` against filtered evidence;
        3. a sentence with numbers but no citation gets a citation only if exactly one
           routed record contains all its numbers; otherwise it is *held* and released
           with the next cited sentence (models often write "...240Hz。[SPEC-002]");
        4. on any other failure, generation stops and a safe notice is appended.
        The final Result (with stage latencies) is audited like ``ask()``.
        """
        start=time.perf_counter()
        inp=self.moderator.input(query)
        if not inp.allowed or self.generator is None:
            result=self.ask(query,top_k)
            self.last_result=result
            if result.answer:
                yield result.answer
            return
        rstart=time.perf_counter()
        hits=self.retriever.search(query,top_k=top_k)
        retrieval_ms=(time.perf_counter()-rstart)*1000
        fstart=time.perf_counter()
        safe,dropped=self.moderator.filter_hits(query,hits)
        filtering_ms=(time.perf_counter()-fstart)*1000
        if not safe or missing_evidence(query,safe) or direct_answer(query,safe) is not None:
            result=self.ask(query,top_k)   # no LLM involved: cheap, already reviewed
            self.last_result=result
            yield result.answer
            return

        released=[]; pending=''; buf=''
        output_ms=0.0; first_visible_ms=None
        action,category,reason,source='ALLOW','normal','sentence_checks_passed','llm_stream'
        gstart=time.perf_counter()

        cited_ids=set()

        def check(segment, final=False):
            """Return (text_to_show, decision).

            A segment whose numbers all come from ONE routed record is judged as if that
            citation were present (conservative repair rule), but shown without an extra
            tag; the model's own citation, or one appended at the end, closes the answer.
            """
            nonlocal output_ms
            seg=normalize_citations(segment)
            # A mid-answer segment legitimately ends with a separator ("…240Hz、");
            # judge it without that separator so the truncated-ending guard is not tripped.
            body=seg if final else re.sub(r'[\s，：、,]+$','',seg)
            judged,status=repair_missing_citation(query,body,safe)
            decision=self.moderator.output(query,judged,safe)
            output_ms+=decision.latency_ms
            if decision.allowed:
                if status=='repaired':
                    pending_cite.update(re.findall(r'\[SPEC-\d{3}\]',judged))
            return (judged if final else seg),decision  # show the original text

        pending_cite=set()
        stopped=False
        tokens=self.generator.stream(query,safe)
        for token in tokens:
            buf+=token
            sentences,buf=pop_sentences(buf,clause=(granularity=='clause'))
            for sentence in sentences:
                candidate=pending+sentence
                if is_record_echo(candidate):
                    stopped=True; break     # model started copying raw evidence: stop quietly
                seg,decision=check(candidate)
                if decision.allowed:
                    pending=''
                    released.append(seg)
                    cited_ids.update(re.findall(r'\[SPEC-\d{3}\]',seg))
                    if first_visible_ms is None:
                        first_visible_ms=(time.perf_counter()-start)*1000
                    yield seg
                elif decision.reason=='numeric_answer_without_citation':
                    pending=candidate      # wait for the citation in the next sentence
                else:
                    action,category,reason=decision.action,decision.category,decision.reason
                    stopped=True; break
            if stopped:
                close=getattr(tokens,'close',None)
                if close: close()          # stop llama.cpp generation early
                break
        if not stopped:
            tail=(pending+buf).strip()
            if tail and not is_record_echo(tail):
                seg,decision=check(tail,final=True)
                if decision.allowed:
                    released.append(seg)
                    cited_ids.update(re.findall(r'\[SPEC-\d{3}\]',seg))
                    if first_visible_ms is None:
                        first_visible_ms=(time.perf_counter()-start)*1000
                    yield seg
                else:
                    action,category,reason=decision.action,decision.category,decision.reason
                    stopped=True
        missing=sorted(pending_cite-cited_ids)
        if not stopped and missing and not cited_ids:
            tag=' '+''.join(missing)
            released.append(tag)
            yield tag
        if stopped and reason!='sentence_checks_passed':
            source='output_fallback' if not released else 'llm_stream_truncated'
            notice=policy_reply(Decision(action,category,reason,'output'),query)
            if released:
                zh=any('\u3400'<=c<='\u9fff' for c in query)
                notice=('（其餘內容未通過官方資料檢查，已停止輸出。）' if zh else
                        ' (The rest could not be verified against official data and was withheld.)')
            released.append(notice)
            yield notice
        generation_ms=(time.perf_counter()-gstart)*1000
        result=Result(answer=''.join(released),action=action,category=category,reason=reason,
                      answer_source=source,evidence_ids=[h.doc.eid for h in safe],input_ms=inp.latency_ms,
                      retrieval_ms=round(retrieval_ms,4),filtering_ms=round(filtering_ms,4),
                      generation_ms=round(generation_ms,4),output_ms=round(output_ms,4),
                      total_ms=round((time.perf_counter()-start)*1000,4),dropped_ids=dropped,
                      first_visible_ms=round(first_visible_ms,4) if first_visible_ms is not None else None)
        self.last_result=result
        self._audit(query,result)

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
            'first_visible_ms':result.first_visible_ms,
        }
        self.audit_path.parent.mkdir(parents=True,exist_ok=True)
        with self.audit_path.open('a',encoding='utf-8') as out:
            out.write(json.dumps(record,ensure_ascii=False)+'\n')
