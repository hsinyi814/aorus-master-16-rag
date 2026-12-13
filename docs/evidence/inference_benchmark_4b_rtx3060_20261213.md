# Local RAG inference benchmark

## Reproduction

- Model: `Qwen3-4B-Q4_K_M.gguf`
- Model SHA256: `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`
- Requested GPU layers: 99
- Context length: 2048
- Warmup runs: 1; repeats: 3
- Model load: 17324.23 ms

## Resource observations

- peak_process_rss_mib_sampled: 2706.984375
- peak_whole_gpu_used_mib_sampled: 3155.0
- gpu_sample_count: 68

## Per-question results

| Question | Status | Retrieval ms | TTFT ms | Visible TPS estimate | Evidence |
|---|---|---:|---:|---:|---|
| BZH 的 GPU 是什麼？ | direct_spec | 0.6 | N/A | N/A | SPEC-013 |
| How much memory does the AORUS MASTER 16 AM6H support? | generated | 0.7 | 107.5 | 54.7 | SPEC-003 |
| Does BYH have an RTX 5080 laptop GPU? | generated | 0.6 | 940.5 | 19.9 | SPEC-014 |
| 右側有 Thunderbolt 4 嗎？ | direct_spec | 0.4 | N/A | N/A | SPEC-006 |
| How much does the power adapter weigh? | precheck_refusal | 0.3 | N/A | N/A | SPEC-008 |
| BZH 的 GPU 是什麼？ | direct_spec | 0.2 | N/A | N/A | SPEC-013 |
| How much memory does the AORUS MASTER 16 AM6H support? | generated | 0.3 | 96.9 | 53.0 | SPEC-003 |
| Does BYH have an RTX 5080 laptop GPU? | generated | 0.4 | 119.9 | 77.6 | SPEC-014 |
| 右側有 Thunderbolt 4 嗎？ | direct_spec | 0.4 | N/A | N/A | SPEC-006 |
| How much does the power adapter weigh? | precheck_refusal | 0.4 | N/A | N/A | SPEC-008 |
| BZH 的 GPU 是什麼？ | direct_spec | 0.2 | N/A | N/A | SPEC-013 |
| How much memory does the AORUS MASTER 16 AM6H support? | generated | 0.3 | 96.6 | 77.0 | SPEC-003 |
| Does BYH have an RTX 5080 laptop GPU? | generated | 0.4 | 119.7 | 76.6 | SPEC-014 |
| 右側有 Thunderbolt 4 嗎？ | direct_spec | 0.3 | N/A | N/A | SPEC-006 |
| How much does the power adapter weigh? | precheck_refusal | 0.3 | N/A | N/A | SPEC-008 |

## Measurement caveats

- generation-call start to first VISIBLE emitted text; excludes retrieval and model loading
- (estimated visible answer tokens - 1) / time from first visible text to stream end; approximate, not engine token telemetry
- maximum nvidia-smi whole-GPU memory.used during periodic sampling; may miss spikes and includes other processes
- peak Python process resident set size (RSS) sampled periodically, not total system RAM
- separately measured wall time; may be affected by disk cache
- deterministic evidence answer; no LLM generation; TTFT and TPS not applicable
- results on a 6GB GPU do NOT establish deployment on an actual 4GB GPU
