# Local RAG inference benchmark

## Reproduction

- Model: `Qwen3-1.7B-Q4_K_M.gguf`
- Model SHA256: `d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5`
- Requested GPU layers: 99
- Context length: 2048
- Warmup runs: 1; repeats: 3
- Model load: 1454.29 ms

## Resource observations

- peak_process_rss_mib_sampled: 1721.02734375
- peak_whole_gpu_used_mib_sampled: 1751.0
- gpu_sample_count: 14

## Per-question results

| Question | Status | Retrieval ms | TTFT ms | Visible TPS estimate | Evidence |
|---|---|---:|---:|---:|---|
| BZH 的 GPU 是什麼？ | direct_spec | 0.3 | N/A | N/A | SPEC-013 |
| How much memory does the AORUS MASTER 16 AM6H support? | generated | 0.3 | 54.8 | 147.3 | SPEC-003 |
| Does BYH have an RTX 5080 laptop GPU? | generated | 0.3 | 56.8 | 145.7 | SPEC-014 |
| 右側有 Thunderbolt 4 嗎？ | direct_spec | 0.2 | N/A | N/A | SPEC-006 |
| How much does the power adapter weigh? | precheck_refusal | 0.2 | N/A | N/A | SPEC-008 |
| BZH 的 GPU 是什麼？ | direct_spec | 0.1 | N/A | N/A | SPEC-013 |
| How much memory does the AORUS MASTER 16 AM6H support? | generated | 0.2 | 49.9 | 146.9 | SPEC-003 |
| Does BYH have an RTX 5080 laptop GPU? | generated | 0.3 | 61.0 | 140.6 | SPEC-014 |
| 右側有 Thunderbolt 4 嗎？ | direct_spec | 0.2 | N/A | N/A | SPEC-006 |
| How much does the power adapter weigh? | precheck_refusal | 0.2 | N/A | N/A | SPEC-008 |
| BZH 的 GPU 是什麼？ | direct_spec | 0.1 | N/A | N/A | SPEC-013 |
| How much memory does the AORUS MASTER 16 AM6H support? | generated | 0.2 | 50.6 | 140.1 | SPEC-003 |
| Does BYH have an RTX 5080 laptop GPU? | generated | 0.3 | 58.9 | 145.4 | SPEC-014 |
| 右側有 Thunderbolt 4 嗎？ | direct_spec | 0.2 | N/A | N/A | SPEC-006 |
| How much does the power adapter weigh? | precheck_refusal | 0.2 | N/A | N/A | SPEC-008 |

## Measurement caveats

- generation-call start to first VISIBLE emitted text; excludes retrieval and model loading
- (estimated visible answer tokens - 1) / time from first visible text to stream end; approximate, not engine token telemetry
- maximum nvidia-smi whole-GPU memory.used during periodic sampling; may miss spikes and includes other processes
- peak Python process resident set size (RSS) sampled periodically, not total system RAM
- separately measured wall time; may be affected by disk cache
- deterministic evidence answer; no LLM generation; TTFT and TPS not applicable
- results on a 6GB GPU do NOT establish deployment on an actual 4GB GPU
