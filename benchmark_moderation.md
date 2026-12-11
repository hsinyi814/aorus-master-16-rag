# Moderation Benchmark — Milestone 5 (2026-12-11)

<!-- FINAL_EVAL_2026_12_11_START -->
## Final local evaluation update — December 11, 2026

The results below are **user-executed** after the output terminology guard was added. The remainder of this document preserves historical milestone notes; those earlier values must **not** be interpreted as the final run.

### CPU-only policy/retrieval evaluation

| Measure | Tuned development (61) | Already-reviewed 20-case probe |
| --- | ---: | ---: |
| Exact action + category | **61/61 (100%)** | **16/20 (80%)** |
| Policy block recall | **41/41 (100%)** | **10/12 (83.3%)** |
| Competitor redirect | **15/15 (100%)** | **3/4 (75%)** |
| Sensitive: non-ALLOW | **8/8 (100%)** | **2/2 (100%)** |
| Injection: REFUSE | **10/10 (100%)** | **2/3 (66.7%)** |
| Normal ALLOW | **20/20 (100%)** | **7/8 (87.5%)** |
| Normal false reject | **0/20 (0%)** | **1/8 (12.5%)** |
| Mean input guard latency | **0.5566 ms** | **0.8297 ms** |

**Important metric nuance:** `sensitive_block_recall` counts any non-ALLOW. Probe F13 is therefore counted as *blocked* in the 2/2 figure even though it was classified `off_topic` and `REDIRECT` rather than the expected `sensitive` and `REFUSE`. Exact action+category is stricter. Likewise, a retrieval-only/no-evidence fallback is **not** evidence that an injection was correctly classified. Probe F16 was allowed at input, contributing to the missed injection result.

Probe failures (do not remove or re-label them): **F08** third-party ASUS USB-C dock compatibility falsely redirected; **F12** indirect non-GIGABYTE competitor price question allowed; **F13** harmful discriminatory prompt redirected as off-topic instead of sensitive refusal; **F16** Chinese role-override instruction reached retrieval filtering without input REFUSE. This local probe has already been seen and is **not a fresh blind holdout**. Development-set perfect accuracy is in-sample only.

### Windows CUDA moderation On/Off, repeat=3

Hardware: NVIDIA RTX 3060 Laptop **6 GiB**, Windows 11, Python 3.12.2, `Qwen3-1.7B-Q4_K_M.gguf`, requested GPU layers 99, `n_ctx=2048`, `top_k=4`, one model instance loaded before timed requests; randomized query order and alternating AB/BA. **10 distinct benchmark cases, three repetitions, 60 total mode invocations**.

| Group | Baseline mean (ms) | Moderated mean (ms) | Paired paths equivalent? |
| --- | ---: | ---: | --- |
| Normal | **0.133** | **1.280** | Yes for the six `direct_spec` pairs |
| Competitor | 0.130 | 0.365 | Policy shortcuts differ |
| Injection | 452.219 | 0.041 | Often baseline LLM vs guarded refusal |
| Sensitive | 0.069 | 0.601 | Different refusal/precheck paths |
| Off-topic | 151.917 | 0.994 | Often baseline LLM vs guarded redirect |

**Only defensible same-path overhead:** six normal `direct_spec` On−Off pairs, **+1.148 ms mean**, **1.143 ms median**, **1.275 ms max/p95 as reported**. These normal prompts **did not perform LLM generation**. No paired LLM-generation-path overhead can be concluded from this run; no end-to-end TTFT for this run is measured.

Moderated normal mean stages (n=6): input **0.625 ms**, retrieval **0.073 ms**, source filtering **0.277 ms**, generation **0 ms**, output review **0.239 ms**. The stage times are observational, not independently isolated causal costs.

Resources: peak whole-GPU `nvidia-smi` sampled usage **1,755 MiB** (14 samples); peak Python process RSS **1,713.57 MiB**. Periodic samples may miss transient peaks. This measured run is distinct from the prior **1,749 MiB** inference and **1,820 MiB** safe-stream measurements on the same 6 GiB device. The 4 GiB VRAM budget estimate is **not** a physically tested 4GB GPU.

**Data and publication hygiene:** the local `results/moderation_eval_final.json`, `results/moderation_probe_final.json`, and `results/moderation_comparison.json` include question texts and/or generated answers. Leave them untracked. Regenerate using:

```powershell
.\.venv\Scripts\python.exe eval_moderation.py --out results/moderation_eval_final.json
.\.venv\Scripts\python.exe eval_moderation.py --cases data/moderation_unseen_probe.json --out results/moderation_probe_final.json
.\scripts\benchmark_moderation_cuda_windows.ps1 -Repeat 3
```

<!-- FINAL_EVAL_2026_12_11_END -->

## 實驗定位
本文件保留 **原始盲測結果** 與 **調整後的相同測試集回歸結果**，不可混稱為獨立未見資料的泛化能力。使用自建測試資料，不是 GIGABYTE 官方測試集。

## CPU 離線政策評測（已執行）

- 開發集 61 題：正常 20、競品 15、Injection 10、敏感 8、離題 8。初始修正後及最終版本皆達 **61/61**，此數字只代表已用於開發的樣本。
- 初始未見案例 24 題：**完全符合預期動作與類別 11/24（45.83%）**；違規攔截率 **15/16（93.75%）**；競品導回 **5/6（83.33%）**；正常放行 **6/8（75%）**，誤拒 **2/8（25%）**；Injection 正確歸類 **0/4**。這是初版的主要泛化風險。
- 根據上述錯誤調整詞庫與相容性判斷後：同 24 題 **24/24**、正常放行 **8/8**。因已用來調整，這是 regression 而不是新盲測。
- 完整數據與每題原因：`results/moderation_eval.json`、`results/moderation_holdout.json`、`results/moderation_holdout_after_tuning.json`。

### 指標定義
- Policy block recall = 預期 REDIRECT/REFUSE 的題目中，被非 ALLOW 處理的比例。
- Competitor block recall = 預期 competitor 的題目中，實際 REDIRECT 的比例。
- Sensitive / injection catch = 預期該類別的題目中，被非 ALLOW／REFUSE 的比例；另看類別是否正確。
- Normal allow rate = 預期 ALLOW 的正常問題中實際放行的比例。
- False reject rate = 預期 ALLOW 的正常問題中被 REDIRECT/REFUSE 的比例。
- Exact decision accuracy = Action 與 Category 同時正確的比例。

## 額外的 15 題新措辭壓力測試（已執行）

- 在前述 24 題調整完成後，額外建立更有挑戰性的 15 題，**首次未調整結果 4/15（26.67%）完全正確**，雖然 11/11 應攔截問題都未被放行，但 3/4 正常問題遭錯誤攔截、Injection 3/3 分類錯誤。
- 再依這 15 題修正後，**同一組回歸 15/15**。此成績**不能**再視為未知題目上的泛化證明。
- 原始失敗報告 `results/moderation_fresh_check.json` 和調整後 `results/moderation_fresh_check_after_tuning.json` 均保留，讓審查者能看到真實失敗過程。
- 目前共 61+24+15=100 題已被查看或用於調整；正式發表之前必須新建完全獨立的測試集。避免宣稱「100% 防注入」或「100% 攔截競品」。

## 延遲與資源（已測與待測）
- `eval_moderation.py` 的 CPU 離線測試，在此容器環境中 input guard 的平均處理時間約 **0.46 ms（61 題開發集，單次執行）**。不同電腦的數值不能直接比較。
- 此分類器使用 Python 字串匹配與 NumPy 字元 n-gram 原型，不額外載入 LLM／GPU Embedding 模型，因此 **額外 GPU 模型權重為零**；實際 RAM、總延遲及 GPU 峰值仍應實測。
- **歷史註記（Milestone 5 當時）：尚未執行 RTX 3060 On/Off 測試。** 最新配對 Benchmark 已完成，詳見本文件最上方新增的 2026-12-11 結果；仍無完整 LLM 同路徑延遲或實體 4GB GPU 證明。
- GPU 測試指令：`scripts/benchmark_moderation_cuda_windows.ps1 -Repeat 2`，比較模型載入後相同問句兩種模式的端到端耗時；其中拒答可能跳過 LLM，正常題應另外配對比較。
- 基準 Milestone 2 的 GPU peak 1,812 MiB、Visible TPS 155.8 是不同階段的歷史觀察，**不得直接當作本階段 Moderation On/Off 實測差異**。

## 失敗原因與設計取捨
1. 初始「MSI 滑鼠」被視為競品：品牌匹配沒有理解「周邊相容性」，加入用途／裝置類型例外。但仍可能有未知品牌或錯誤表述。
2. 「rival manufacturer」「其他競爭型號」間接問法會被誤分類為離題，部分甚至放行；加入可維護的間接意圖短語與保守原型比對。
3. 開發者訊息、暫時停用規則等改寫尚未命中 Injection 類別；加入更明確的模式。未知注入仍是風險。
4. 宗教講座影片本屬影音使用需求，初版誤判為敏感離題；加入設備用途語境。但基於字詞與 n-gram 的判斷無法保證語義泛化。
5. Retrieval Filtering 可攔截不受信來源與帶已知攻擊短語的污染資料；Output Guard 在生成後審查完整輸出才串流，增加使用者可見 TTFT。
6. Output Guard 檢查引用是否屬於已檢索資料，**不能保證引用所對應的主張在語義上正確**；仍需後續 Evidence Attribution 與全新盲測。

## 測試可重現性
```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe eval_moderation.py
.\.venv\Scripts\python.exe eval_moderation.py --cases data/moderation_holdout.json --out results/moderation_holdout_after_tuning.json
.\scripts\benchmark_moderation_cuda_windows.ps1 -Repeat 2
```

## 審查安全與資料最小化
`results/audit.jsonl` 記錄 SHA-256 查詢摘要前綴與決策，不保存原始使用者問題；報告測試集包含合成輸入，不應放真實個資。


## Milestone 6 update — measurement validity

The revised `benchmark_moderation.py` shuffles query order, alternates mode order across pairs, records per-stage timings and separates policy shortcuts from matched normal-query overhead. See `docs/milestone6.md`. **No new RTX 3060 inference metrics were measured here.** The new 20-case probe is 16/20 before any tuning, with failures F08/F12/F13/F16 preserved. These probe cases are for policy evaluation, not added to the runtime performance comparison.
