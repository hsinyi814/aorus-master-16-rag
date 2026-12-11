from aorus_rag.pipeline import normalize_citations
from benchmark_moderation import produce_report


def test_duplicate_spec_citation_with_chinese_period():
    a='配備 RTX 5090 [SPEC-013]。[SPEC-013]'
    assert normalize_citations(a)=='配備 RTX 5090 [SPEC-013]。'


def test_duplicate_spec_citation_without_punctuation():
    assert normalize_citations('Test [SPEC-001] [SPEC-001]')=='Test [SPEC-001]'


def test_distinct_citations_remain():
    a='A [SPEC-001]。B [SPEC-002]'
    assert normalize_citations(a)==a


def test_paired_comparison_separates_mismatched_paths():
    rows=[
        {'repeat':0,'id':'n1','group':'normal','mode':'baseline','source':'llm','total_ms':200,'stages_ms':{}},
        {'repeat':0,'id':'n1','group':'normal','mode':'moderated','source':'llm','total_ms':250,'stages_ms':{'input':1,'retrieval':2,'filtering':3,'generation':243,'output':1}},
        {'repeat':0,'id':'n2','group':'normal','mode':'baseline','source':'llm','total_ms':200,'stages_ms':{}},
        {'repeat':0,'id':'n2','group':'normal','mode':'moderated','source':'direct_spec','total_ms':1,'stages_ms':{'input':1,'retrieval':0,'filtering':0,'generation':0,'output':0}},
    ]
    report=produce_report([{},{}], rows, {}, {})
    assert report['paired_normal']['comparable_pairs']==1
    assert report['paired_normal']['delta_on_minus_off']['mean_ms']==50
