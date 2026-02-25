import cv2
import numpy as np
import tensorflow as tf
import time

# --- تنظیمات ---
MODEL_PATH = 'angry_disgust_model.h5' # نام فایل مدل خود را چک کنید
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

# بارگذاری مدل
print("Loading model... Please wait.")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
except:
    print(f"Error: Could not load {MODEL_PATH}")
    exit()

# بارگذاری تشخیص چهره
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# باز کردن وبکم
cap = cv2.VideoCapture(0)

# متغیرهای محاسبه FPS
prev_frame_time = 0
new_frame_time = 0

print("Starting Webcam...")

while True:
    # خواندن فریم
    ret, frame = cap.read()
    if not ret:
        break

    # شروع تایمر برای کل پروسه فریم
    new_frame_time = time.time()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    inference_ms = 0 # ذخیره زمان استنتاج

    for (x, y, w, h) in faces:
        # رسم مستطیل
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # --- آماده‌سازی تصویر برای مدل ---
        roi = frame[y:y+h, x:x+w]
        try:
            roi_resized = cv2.resize(roi, (96, 96)) # سایز ورودی مدل
            roi_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2RGB)
            roi_norm = roi_rgb.astype("float") / 255.0
            roi_batch = np.expand_dims(roi_norm, axis=0)

            # --- اندازه‌گیری زمان استنتاج (فقط مدل) ---
            start_inf = time.time()
            prediction = model.predict(roi_batch, verbose=0)[0][0]
            end_inf = time.time()
            
            # محاسبه زمان به میلی‌ثانیه
            inference_ms = (end_inf - start_inf) * 1000

            # تعیین لیبل
            if prediction < 0.5:
                label = "Angry"
                conf = (1 - prediction) * 100
                col = (0, 0, 255)
            else:
                label = "Disgust"
                conf = prediction * 100
                col = (0, 255, 0)
            
            # نمایش متن
            text = f"{label}: {conf:.1f}%"
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)

        except Exception as e:
            pass

    # --- محاسبه FPS ---
    fps = 1 / (new_frame_time - prev_frame_time)
    prev_frame_time = new_frame_time

    # --- نمایش آمار سرعت روی تصویر ---
    # FPS: تعداد فریم در ثانیه (هر چه بالاتر بهتر)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # Inference Time: زمان تاخیر مدل (هر چه کمتر بهتر)
    # اگر زیر 1000 میلی‌ثانیه باشد یعنی سریعتر از 1 ثانیه است
    cv2.putText(frame, f"Model Latency: {inference_ms:.1f} ms", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # وضعیت:
    status_color = (0, 255, 0) if inference_ms < 100 else (0, 0, 255)
    status_text = "Status: Real-time" if inference_ms < 100 else "Status: Lagging"
    cv2.putText(frame, status_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    cv2.imshow('Speed Test (Benchmark)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()