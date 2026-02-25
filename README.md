# Emotion Detection — Innostart

Real-time emotion detection (binary: Angry vs Disgust) using TensorFlow/Keras and TFLite.
This repository contains trained models, demo scripts for webcam inference, and a small benchmark utility.

---

## Contents
- `angry_disgust_model.h5` — trained Keras model (binary: Angry vs Disgust)
- `emotion_model.tflite`, `emotion_model_v2.tflite` — TFLite converted models
- `Real-time-Test.py` — realtime webcam demo using the Keras `.h5` model
- `run_tflite.py` — realtime webcam demo using a TFLite interpreter (tflite-runtime or `tensorflow.lite`)
- `benchmark_emotion.py` — measures model latency and FPS (Keras model)
- `ED_Shoroe_(1).ipynb` — notebook with experiments/visualization

---

## Requirements (recommended)
- Python 3.10
- pip
- Packages: `numpy`, `opencv-python`, `tensorflow` (or `tflite-runtime` for TFLite-only inference), `h5py` (optional)

Example install (POSIX/macOS):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install numpy opencv-python h5py tensorflow
# If you prefer a smaller runtime for TFLite-only inference:
# pip install tflite-runtime
```

Note for Apple Silicon (M1/M2): if you want macOS native TF builds and GPU acceleration:

```bash
pip install tensorflow-macos tensorflow-metal
```

If `pip install tflite-runtime` fails on your machine, installing `tensorflow` will allow `run_tflite.py` to fall back to `tensorflow.lite`.

---

## Quick Start

1. Clone or ensure repository is present locally (already done).
2. Create and activate a virtual environment (see above).
3. Run one of the demos:

Keras (.h5) realtime demo:

```bash
python Real-time-Test.py
```

Keras benchmark (shows FPS and model latency overlay):

```bash
python benchmark_emotion.py
```

TFLite realtime demo:

```bash
python run_tflite.py
```

Open the notebook with:

```bash
jupyter notebook ED_Shoroe_(1).ipynb
```

Press `q` in any demo window to quit.

---

## What the scripts show / expected outputs
- `Real-time-Test.py` and `run_tflite.py` overlay a label and confidence for each detected face.
- `benchmark_emotion.py` overlays `FPS`, `Model Latency: <ms>` and a `Status` text. The code uses `inference_ms < 100` as the threshold for `Status: Real-time`.
- `run_tflite.py` prints the model input shape at startup and shows `FPS` and `Latency` on the video.

Interpretation:
- Higher `FPS` is better (more frames processed per second).
- Lower `Model Latency` (ms) is better; values < 100 ms indicate near real-time performance on typical CPUs.

---

## Troubleshooting
- "Model not found" or import errors: make sure you run scripts from the repository root or update the `MODEL_PATH` constant in the script to the correct filename/location.
- Webcam not accessible: try a different camera index in `cv2.VideoCapture(0)` (for example `1`) and verify camera permissions on macOS.
- `ImportError` for TFLite: either install `tflite-runtime` or `tensorflow` (the scripts fall back to `tensorflow.lite`).
- OpenCV GUI/window issues on headless servers: use `opencv-python-headless` or run on a desktop environment.

---

## Reproducing measurements programmatically
To record latency/FPS values automatically, modify `benchmark_emotion.py` or `run_tflite.py` to append `inference_ms` and `fps` to a CSV file. Example snippet to add inside the main loop after measurement:

```python
with open('results.csv', 'a') as f:
    f.write(f"{time.time()},{fps:.2f},{inference_ms:.2f}\n")
```

Then run the benchmark for a fixed time and analyze `results.csv` with pandas or Excel.

---

## Large model files & Git LFS (recommended)
The repository contains model files that may be large. If you plan to continue storing model binaries in this repo, enable Git LFS to avoid repository bloat:

```bash
git lfs install
git lfs track "*.h5"
git lfs track "*.tflite"
git add .gitattributes
git add *.h5 *.tflite
git commit -m "Track model files with Git LFS"
git push origin main
```

Note: If models are already pushed, consider migrating them to LFS and cleaning history (careful — this rewrites Git history).

---

## Notes and credits
- Models provided as-is for demo and research/education purposes.
- If you want me to add a `requirements.txt`, enable Git LFS, or create a short script to log results automatically, tell me and I'll add it.

---

# راه‌اندازی و توضیحات (فارسی)

پروژه تشخیص احساس (خشم در برابر انزجار) به‌صورت بلادرنگ با استفاده از مدل‌های TensorFlow/Keras و TFLite.

## فایل‌های موجود
- `angry_disgust_model.h5` — مدل Keras (دو‌کلاسه)
- `emotion_model.tflite`, `emotion_model_v2.tflite` — نسخه‌های تبدیل‌شده به TFLite
- `Real-time-Test.py` — اجرای وبکم با مدل Keras
- `run_tflite.py` — اجرای وبکم با مفسر TFLite
- `benchmark_emotion.py` — اندازه‌گیری زمان استنتاج و FPS
- `ED_Shoroe_(1).ipynb` — دفترچه یادداشت (Jupyter)

## نیازمندی‌ها
- Python 3.10 توصیه می‌شود
- بسته‌ها: `numpy`, `opencv-python`, `tensorflow` یا `tflite-runtime`, `h5py`

نصب نمونه (macOS / لینوکس):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install numpy opencv-python h5py tensorflow
# برای اجرای فقط TFLite (در صورت تمایل):
# pip install tflite-runtime
```

برای مک با تراشه Apple Silicon (M1/M2) می‌توانید از `tensorflow-macos` و `tensorflow-metal` برای شتاب سخت‌افزاری استفاده کنید.

## اجرای سریع
- اجرای دمو Keras:

```bash
python Real-time-Test.py
```

- اجرای بنچمارک:

```bash
python benchmark_emotion.py
```

- اجرای دمو با TFLite:

```bash
python run_tflite.py
```

- خروج: کلید `q` را فشار دهید.

## خروجی‌ها و تفسیر
- متن لیبل و درصد اطمینان روی تصویر نمایش داده می‌شود.
- بنچمارک زمان استنتاج (ms) و FPS را نمایش می‌دهد و اگر زمان استنتاج کمتر از 100 میلی‌ثانیه باشد، وضعیت `Real-time` نشان داده می‌شود.

## رفع اشکال رایج
- خطای پیدا نکردن مدل: مسیر/نام فایل را بررسی کنید یا مقدار متغیر `MODEL_PATH` را در اسکریپت به‌روزرسانی کنید.
- دوربین کار نمی‌کند: اندیس دوربین را تغییر دهید یا دسترسی دوربین را در تنظیمات سیستم چک کنید.
- خطا در نصب `tflite-runtime`: بجای آن `tensorflow` را نصب کنید تا اسکریپت از `tensorflow.lite` استفاده کند.

## پیشنهادها
- استفاده از Git LFS برای فایل‌های مدل بزرگ پیشنهاد می‌شود (دستورات بالا).
- اگر می‌خواهید، می‌توانم فایل `requirements.txt` بسازم یا اسکریپت‌هایی برای ذخیره خودکار نتایج اضافه کنم.

---

If anything in this README is unclear or you want extra automation (requirements file, LFS migration, results logger), tell me and I'll add it.
