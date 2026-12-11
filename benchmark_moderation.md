# Moderation Benchmark — Milestone 5 (2026-12-11)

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
- **尚未在使用者 RTX 3060 執行 Moderation On/Off GPU Benchmark；不能宣稱完整管線的性能提升或 4GB 硬體驗證。**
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
