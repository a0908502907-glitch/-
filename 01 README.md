# 寵物居家吠叫即時偵測與推播系統

- **課號與課程名稱**：BA5077 AIoT產品發展實作
- **學號與姓名**：113401504 孫翊馨
- **指導老師**：劉書銘、陳炫碩

## 作品說明
使用 `sounddevice` 擷取 16 kHz 單聲道音訊，先以 RMS 音量門檻過濾安靜時段，再透過 Google YAMNet 預訓練模型辨識犬吠聲；當連續命中達門檻且過冷卻時間後，將片段存為 `.wav` 並透過 Pushover API 發送手機通知。

## 執行方式
1. 安裝套件：`pip install numpy requests sounddevice tensorflow tensorflow-hub scipy`
2. 啟動程式（按 `Ctrl + C` 停止）：`python bark_monitor.py`

## 成果證據
- **終端機辨識與推播輸出**：顯示 `RMS`、`Bark` 分數、Top2 類別與 `-> Pushover 手機推播已送出`。<img width="546" height="210" alt="image" src="https://github.com/user-attachments/assets/bd7e6ee5-0715-4914-90ea-ae49f48eff40" />

- **手機 Pushover 通知**：收到標題 `Dog Barking Alert` 的推播，顯示信心度與 `.wav` 檔名。<img width="960" height="700" alt="image" src="https://github.com/user-attachments/assets/2a4269c1-58b6-4679-bda6-edb23ae88a17" />

- **專案構想簡報**：  [AIoT 寵物居家吠叫及時偵測與推播.pdf]是報告簡報檔案主要運用Respberry Pi的 [智慧貓砂盆健康檢測.pdf] 的其中一項相關功能 

## 與課程內容的關聯
- **預訓練模型應用**：直接套用 YAMNet 完成聲音事件分類，快速建立 AI 應用原型。
- **訊號前處理與效能**：以 RMS 音量門檻跳過安靜片段，降低無效推論負擔。
- **誤報權衡與系統整合**：透過信心度門檻、連續命中與冷卻時間減少誤觸，並串接 Pushover 完成完整通知流程，同時以 `.gitignore` 排除暫存與錄音檔。
- **運用Respberry Pi 辨識貓咪身分**:完成智慧貓砂盆的第二階段。
