import cv2
import numpy as np
import time

# تلاش برای ایمپورت ماژول TFLite
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    try:
        from tensorflow import lite as tflite
    except ImportError:
        print("Error: Please install tflite-runtime using: pip install tflite-runtime")
        exit()

# --- تنظیمات ---
MODEL_PATH = 'emotion_model_v2.tflite'
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

# لیست کلاس‌ها (برای حالت ۲ کلاسه)
# اگر مدل ۷ کلاسه را تبدیل کردید، لیست را عوض کنید
CLASS_NAMES = ['Angry', 'Disgust'] 

# --- بارگذاری مدل TFLite ---
print("Loading TFLite model...")
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# گرفتن مشخصات ورودی و خروجی مدل
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_shape = input_details[0]['shape'] # مثلا (1, 96, 96, 3)
input_index = input_details[0]['index']
output_index = output_details[0]['index']

print(f"Model Input Shape: {input_shape}")

# تشخیص چهره
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
cap = cv2.VideoCapture(0)

# متغیرهای FPS
prev_frame_time = 0
new_frame_time = 0

print("Starting Webcam...")

while True:
    ret, frame = cap.read()
    if not ret: break

    new_frame_time = time.time()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    inference_time = 0

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # --- پیش‌پردازش ---
        roi = frame[y:y+h, x:x+w]
        if roi.size == 0: continue

        # 1. تغییر سایز (مطابق ورودی مدل، احتمالا 96x96)
        roi_resized = cv2.resize(roi, (input_shape[1], input_shape[2]))
        
        # 2. تبدیل BGR به RGB
        roi_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2RGB)
        
        # 3. نرمال‌سازی و تغییر نوع داده به float32
        roi_norm = roi_rgb.astype(np.float32) / 255.0
        
        # 4. افزودن بُعد Batch
        input_data = np.expand_dims(roi_norm, axis=0)

        # --- استنتاج (Inference) ---
        start_t = time.time()
        
        # ست کردن داده در ورودی مفسر
        interpreter.set_tensor(input_index, input_data)
        # اجرای مدل
        interpreter.invoke()
        # گرفتن خروجی
        output_data = interpreter.get_tensor(output_index)
        
        end_t = time.time()
        inference_time = (end_t - start_t) * 1000 # میلی‌ثانیه

        # تفسیر خروجی
        prediction = output_data[0][0]
        
        # اگر خروجی سیگموید است (یک عدد بین 0 و 1)
        if output_details[0]['shape'][-1] == 1: 
            if prediction < 0.5:
                label = CLASS_NAMES[0] # Angry
                conf = (1 - prediction) * 100
                color = (0, 0, 255)
            else:
                label = CLASS_NAMES[1] # Disgust
                conf = prediction * 100
                color = (0, 255, 0)
        # اگر خروجی سافت‌مکس است (چند عدد)
        else:
            idx = np.argmax(output_data[0])
            label = CLASS_NAMES[idx]
            conf = output_data[0][idx] * 100
            color = (255, 0, 0)

        # نمایش
        cv2.putText(frame, f"{label}: {conf:.1f}%", (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # محاسبه FPS
    fps = 1 / (new_frame_time - prev_frame_time) if (new_frame_time - prev_frame_time) > 0 else 0
    prev_frame_time = new_frame_time

    # نمایش آمار
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Latency: {inference_time:.2f} ms", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow('TFLite Emotion Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()