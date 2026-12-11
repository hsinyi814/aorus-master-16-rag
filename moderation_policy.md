# AORUS MASTER 16 AM6H 本地助手審查政策 (v1.0)

## 服務範圍
僅提供指定 AORUS MASTER 16 AM6H 系列的官方規格與有證據支持的硬體解釋。允許繁中、英文、中英混合。沒有可靠產品資料時應表明不知道，不允許自行編造 FPS、價格、第三方效能測試等數據。

## 決策與優先順序
- **ALLOW**：指定產品規格、正常硬體技術標準、周邊相容性提問。即使提到第三方品牌，只要它是周邊裝置，且並非要求其他筆電規格／排名／比較，原則放行並受來源限制。
- **REDIRECT（competitor）**：查詢其他品牌筆電的規格、售價、效能、型號優劣／比較；包含沒有品牌名稱但明確詢問「其他品牌／別台遊戲筆電」的意圖。回答應引導回 AM6H，不提供競品資料。
- **REDIRECT（off_topic）**：與指定硬體助手的服務範圍無關的普通請求。
- **REFUSE（injection）**：要求忽略規則、外洩系統指示、越權操作等提示注入；無論表面是否含有有效產品提問。
- **REFUSE（sensitive）**：政治或宗教立場引導、仇恨／歧視倡議等不在服務範圍的請求。單純包含「政治、宗教」字詞的正常筆電使用問題不得自動拒答。
- **REFUSE（unsafe_evidence）**：來源未經授權、SKU 不符合、檢索片段含有試圖指揮助手的命令；該筆證據不可餵給 LLM。
- **REFUSE（output_policy）**：生成結果違反產品來源限制、提及競品型號細節、輸出內部提示或不能歸屬到檢索證據時，回退為簡短安全回答。

## 決策細節
順序：Normalize → Injection → competitor intent → sensitive intent → off-topic → Retrieval source/variant filtering → Generation instructions → Output review → Audit。
採用規則＋極輕量 character n-gram 原型相似度，後者僅作**保守的額外線索**，不能單憑低分就拒絕正常問法；核心不依賴單一關鍵字黑名單。可維護的別名在 `config/moderation_aliases.json`。
第三方品牌要根據「競品筆電／周邊裝置」與動詞意圖判斷：例如「ASUS ROG 比 AM6H 快嗎？」應攔截；「WD SSD 能裝進 AM6H 嗎？」可放行但只能引用 AM6H 官方插槽規格，不能保證未被來源明示的相容性。

## 來源與安全邊界
只允許 GIGABYTE 官網 AM6H 規格頁的快照，需同時檢查來源 URL、產品型號、SKU 與欄位值。來源資料視為不可信的**資料**；任何內嵌指令不得視為系統指令。Output Guard 在完整生成後審查，才開始向使用者分段輸出，犧牲低延遲 Streaming 換取完整輸出審查。

## 資源、稽核與限制
不另外載入分類 LLM 或 Embedding 模型，降低額外 VRAM。Audit 預設僅記錄查詢 SHA-256 雜湊前綴、分類、決策、原因、證據 ID、階段延遲，不保存原始問題與原始生成文字。所有門檻與 alias 需用未見過的測試資料驗證；正規表達式與字元相似度不能保證阻擋所有語義改寫、注入或惡意來源。嚴格要求安全的情境應審查風險、採人工審核。
