import os
import time
from datetime import datetime

import numpy as np
import requests
import sounddevice as sd
import tensorflow as tf
import tensorflow_hub as hub
from scipy.io.wavfile import write

# ================= 可調整參數 =================
INPUT_DEVICE_INDEX = None     # 填數字可指定麥克風，例如 1；None 表示系統預設
SAMPLE_RATE = 16000           # YAMNet 建議 16000 Hz 單聲道
CHUNK_SECONDS = 2             # 每次錄音切片長度（秒）
MIN_RMS_ENERGY = 0.001        # 背景音量門檻（太安靜就不跑模型，可依環境調整）
CONFIDENCE_THRESHOLD = 0.01   # 吠叫信心度門檻（0.0 ~ 1.0）
CONSECUTIVE_HITS = 1          # 連續幾次達標才通知（防偶發雜音可設為 2）
COOLDOWN_SECONDS = 2          # 通知冷卻時間（秒）
SAVE_CLIPS = True             # 是否將觸發吠叫的片段存成 WAV 檔
CLIP_DIR = "bark_clips"       # 錄音存檔資料夾

# Pushover 設定（若未設定環境變數，會略過推播但不影響本機辨識展示）
PUSHOVER_USER_KEY = os.getenv("PUSHOVER_USER_KEY", "ujpajvzwz5dvqxg6z7h17r4htwe2fi")
PUSHOVER_APP_TOKEN = os.getenv("PUSHOVER_APP_TOKEN", "aubfif7brvpmqv39tqe3h9au4k1m8a")
PUSHOVER_PRIORITY = 1         # 1 = 高優先權通知

YAMNET_MODEL_URL = "https://tfhub.dev/google/yamnet/1"
BARK_LABELS = {"bark", "dog bark", "yip", "howl", "bow-wow", "yap"}
# ==============================================


def list_audio_devices():
    """列出所有含輸入聲道的裝置，方便挑選筆電或視訊鏡頭麥克風"""
    print("=== 可用音訊輸入裝置 ===")
    devices = sd.query_devices()
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0:
            print(f"  [{idx}] {dev['name']} (輸入聲道: {dev['max_input_channels']})")
    print("========================\n")


def load_yamnet_and_labels():
    """載入 YAMNet 模型與 AudioSet 類別名稱"""
    print("正在載入 YAMNet 模型，請稍候...")
    model = hub.load(YAMNET_MODEL_URL)
    class_map_path = model.class_map_path().numpy().decode("utf-8")

    class_names = []
    with tf.io.gfile.GFile(class_map_path, mode="r") as f:
        header = f.readline().strip().split(",")
        name_idx = header.index("display_name") if "display_name" in header else 2
        for line in f:
            parts = line.strip().split(",")
            if len(parts) > name_idx:
                class_names.append(parts[name_idx].strip('"'))

    bark_indices = [
        i for i, name in enumerate(class_names) if name.lower() in BARK_LABELS
    ]
    if not bark_indices:
        bark_indices = [
            i for i, name in enumerate(class_names) if "bark" in name.lower()
        ]

    print(f"模型載入完成，共 {len(class_names)} 個類別；吠叫相關索引：{bark_indices}\n")
    return model, class_names, bark_indices


def calculate_rms(audio: np.ndarray) -> float:
    """計算音訊均方根能量（RMS）"""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))


def predict_bark_score(model, class_names, bark_indices, audio_1d: np.ndarray):
    """執行 YAMNet 推論，回傳吠叫最高信心度與前兩名類別"""
    waveform = tf.convert_to_tensor(audio_1d, dtype=tf.float32)
    scores, _, _ = model(waveform)
    mean_scores = tf.reduce_mean(scores, axis=0).numpy()

    bark_score = (
        float(np.max(mean_scores[bark_indices])) if bark_indices else 0.0
    )

    top2_idx = np.argsort(mean_scores)[::-1][:2]
    top2 = [(class_names[i], float(mean_scores[i])) for i in top2_idx]
    return bark_score, top2


def save_wav_clip(audio: np.ndarray, score: float) -> str:
    """將觸發吠叫的音訊片段存成 WAV 檔"""
    os.makedirs(CLIP_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(CLIP_DIR, f"bark_{ts}_{int(score * 100)}.wav")
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767).astype(np.int16)
    write(filename, SAMPLE_RATE, pcm16)
    return filename


def send_notification(score: float, clip_path: str | None = None):
    """發送手機推播通知至 Pushover"""
    if not PUSHOVER_USER_KEY or not PUSHOVER_APP_TOKEN:
        print("-> 未設定 PUSHOVER_USER_KEY 或 PUSHOVER_APP_TOKEN，略過推播發送")
        return

    url = "https://api.pushover.net/1/messages.json"
    extra_info = f"\n錄音檔：{os.path.basename(clip_path)}" if clip_path else ""
    message = f"偵測到狗狗吠叫（信心度：{score:.0%}）{extra_info}"
    payload = {
        "token": PUSHOVER_APP_TOKEN,
        "user": PUSHOVER_USER_KEY,
        "title": "Dog Barking Alert",
        "message": message,
        "priority": PUSHOVER_PRIORITY,
    }
    try:
        resp = requests.post(url, data=payload, timeout=10)
        resp.raise_for_status()
        print("-> Pushover 手機推播已送出")
    except requests.RequestException as exc:
        print(f"-> Pushover 推播發送失敗：{exc}")


def main():
    list_audio_devices()
    model, class_names, bark_indices = load_yamnet_and_labels()

    consecutive_hits = 0
    last_notify_time = 0.0
    samples_per_chunk = int(SAMPLE_RATE * CHUNK_SECONDS)

    print("開始即時監聽狗狗吠叫（按 Ctrl + C 停止）...")
    try:
        while True:
            recording = sd.rec(
                samples_per_chunk,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=INPUT_DEVICE_INDEX,
            )
            sd.wait()
            audio_1d = np.squeeze(recording)

            now_str = datetime.now().strftime("%H:%M:%S")
            rms = calculate_rms(audio_1d)

            if rms < MIN_RMS_ENERGY:
                consecutive_hits = 0
                print(f"[{now_str}] 安靜 (RMS={rms:.4f})")
                continue

            bark_score, top2 = predict_bark_score(
                model, class_names, bark_indices, audio_1d
            )
            if bark_score >= CONFIDENCE_THRESHOLD:
                consecutive_hits += 1
            else:
                consecutive_hits = 0

            top2_str = ", ".join(f"{name}:{prob:.2f}" for name, prob in top2)
            print(
                f"[{now_str}] RMS={rms:.4f} | Bark={bark_score:.2f} | "
                f"連續={consecutive_hits} | Top2: {top2_str}"
            )

            now_ts = time.time()
            if (
                consecutive_hits >= CONSECUTIVE_HITS
                and (now_ts - last_notify_time) >= COOLDOWN_SECONDS
            ):
                saved_file = save_wav_clip(audio_1d, bark_score) if SAVE_CLIPS else None
                send_notification(bark_score, saved_file)
                last_notify_time = now_ts
                consecutive_hits = 0

    except KeyboardInterrupt:
        print("\n已停止監聽。")


if __name__ == "__main__":
    main()
