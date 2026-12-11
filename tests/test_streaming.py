from aorus_rag.generation import suppress_thinking
from aorus_rag.benchmark import write_markdown


def test_non_thinking_stream_unchanged():
    assert ''.join(suppress_thinking(iter(['BZH ', 'RTX 5090']))) == 'BZH RTX 5090'


def test_split_think_tags_are_not_exposed():
    chunks = ['<thi', 'nk>secret', '</thi', 'nk>正確', '答案']
    assert ''.join(suppress_thinking(iter(chunks))) == '正確答案'


def test_no_think_tag_already_empty():
    assert ''.join(suppress_thinking(iter(['<think></think>', 'A']))) == 'A'


def test_unclosed_thinking_never_leaks():
    assert ''.join(suppress_thinking(iter(['<think>secret']))) == ''


def test_markdown_report(tmp_path):
    results = {'environment': {'model_filename':'model.gguf', 'model_sha256':'abc', 'gpu_layers_requested':1,
               'context_size':2048, 'warmup_runs':1, 'repeats':1}, 'model_load_ms':30,
               'resource': {'peak_process_rss_mib_sampled':12, 'peak_whole_gpu_used_mib_sampled':None},
               'samples': [{'question':'Q?', 'status':'generated','retrieval_ms':5.0,'ttft_ms':8.0,
                            'visible_tps_estimate':20.0,'evidence_ids':['SPEC-001']}],
               'methodology': {'a':'not target hardware proof'}}
    path = tmp_path / 'report.md'
    write_markdown(results, path)
    assert 'SPEC-001' in path.read_text(encoding='utf-8')
    assert 'not measured' in path.read_text(encoding='utf-8')
