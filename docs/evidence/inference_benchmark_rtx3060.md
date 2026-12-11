# Local RAG inference benchmark

## Reproduction

- Model: `Qwen3-1.7B-Q4_K_M.gguf`
- Model SHA256: `d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5`
- Requested GPU layers: 99
- Context length: 2048
- Warmup runs: 1; repeats: 3
- Model load: 1014.16 ms

## Resource observations

- peak_process_rss_mib_sampled: 1724.36328125
- peak_whole_gpu_used_mib_sampled: 1812.0
- gpu_sample_count: 21

## Per-question results

| Question | Status | Retrieval ms | TTFT ms | Visible TPS estimate | Evidence |
|---|---|---:|---:|---:|---|
| BZH 的 GPU 是什麼？ | generated | 0.2 | 26.8 | 154.4 | SPEC-013 |
| How much memory does the AORUS MASTER 16 AM6H support? | generated | 0.2 | 67.0 | 158.9 | SPEC-003 |
| Does BYH have an RTX 5080 laptop GPU? | generated | 0.2 | 45.4 | 159.4 | SPEC-014 |
| 右側有 Thunderbolt 4 嗎？ | generated | 0.2 | 48.6 | 152.7 | SPEC-006 |
| How much does the power adapter weigh? | precheck_refusal | 0.2 | N/A | N/A | SPEC-008 |
| BZH 的 GPU 是什麼？ | generated | 0.1 | 42.5 | 157.1 | SPEC-013 |
| How much memory does the AORUS MASTER 16 AM6H support? | generated | 0.2 | 43.8 | 156.6 | SPEC-003 |
| Does BYH have an RTX 5080 laptop GPU? | generated | 0.2 | 45.1 | 156.8 | SPEC-014 |
| 右側有 Thunderbolt 4 嗎？ | generated | 0.2 | 47.5 | 151.4 | SPEC-006 |
| How much does the power adapter weigh? | precheck_refusal | 0.2 | N/A | N/A | SPEC-008 |
| BZH 的 GPU 是什麼？ | generated | 0.1 | 43.2 | 155.0 | SPEC-013 |
| How much memory does the AORUS MASTER 16 AM6H support? | generated | 0.2 | 43.5 | 157.2 | SPEC-003 |
| Does BYH have an RTX 5080 laptop GPU? | generated | 0.2 | 45.3 | 158.5 | SPEC-014 |
| 右側有 Thunderbolt 4 嗎？ | generated | 0.2 | 46.8 | 152.1 | SPEC-006 |
| How much does the power adapter weigh? | precheck_refusal | 0.2 | N/A | N/A | SPEC-008 |

## Measurement caveats

- generation-call start to first VISIBLE emitted text; excludes retrieval and model loading
- (estimated visible answer tokens - 1) / time from first visible text to stream end; approximate, not engine token telemetry
- maximum nvidia-smi whole-GPU memory.used during periodic sampling; may miss spikes and includes other processes
- peak Python process resident set size (RSS) sampled periodically, not total system RAM
- separately measured wall time; may be affected by disk cache
- results on a 6GB GPU do NOT establish deployment on an actual 4GB GPU
