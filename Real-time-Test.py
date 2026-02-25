import cv2
import numpy as np
import tensorflow as tf

# 1. بارگذاری مدل آموزش دیده
# فایل مدل را کنار همین اسکریپت قرار دهید
model = tf.keras.models.load_model('angry_disgust_model.h5')

# دیکشنری لیبل‌ها
emotion_dict = {0: "Angry (Khashm)", 1: "Disgust (Enzejar)"}

# بارگذاری طبقه بندی کننده چهره (Haar Cascade)
# این فایل معمولا با نصب opencv نصب می‌شود، اگر خطا داد فایل xml را دانلود کنید
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. باز کردن وبکم
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # تبدیل به خاکستری برای تشخیص چهره
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # رسم کادر دور صورت
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # استخراج ناحیه صورت (ROI)
        roi_gray = gray[y:y + h, x:x + w]
        
        try:
            # 3. پیش‌پردازش تصویر دقیقاً مشابه مرحله آموزش
            # تغییر سایز به 96x96 (همانند مدل کولب)
            roi_resized = cv2.resize(roi_gray, (96, 96))
            
            # نرمال سازی
            roi_normalized = roi_resized.astype("float") / 255.0
            
            # تبدیل به فرمت مدل (اضافه کردن بعد کانال و بچ)
            # تبدیل به 3 کانال (RGB)
            roi_rgb = np.stack((roi_normalized,)*3, axis=-1)
            
            # اضافه کردن بعد بچ: (1, 96, 96, 3)
            img_input = np.expand_dims(roi_rgb, axis=0)

            # 4. پیش‌بینی
            prediction = model.predict(img_input, verbose=0)[0][0]
            
            # تفسیر خروجی (آستانه 0.5)
            if prediction < 0.5:
                label = emotion_dict[0] # Angry
                confidence = (1 - prediction) * 100
                color = (0, 0, 255) # قرمز برای خشم
            else:
                label = emotion_dict[1] # Disgust
                confidence = prediction * 100
                color = (0, 255, 0) # سبز برای انزجار

            # نمایش متن
            label_text = f"{label}: {confidence:.2f}%"
            cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
        except Exception as e:
            print(e)
            pass

    # نمایش تصویر
    cv2.imshow('Emotion Detector (Angry vs Disgust)', frame)

    # خروج با دکمه q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()