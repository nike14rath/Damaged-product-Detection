import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
import threading

# ==============================
# Load Models
# ==============================
detector = YOLO("yolov8n.pt")  # object detection
classifier = tf.keras.models.load_model("damage_detection_model.keras")

# ==============================
# Classification Function
# ==============================
def classify_crop(crop):
    img = cv2.resize(crop, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = classifier.predict(img, verbose=0)
    prob = pred[0][0]

    if prob > 0.5:
        return "Undamaged", prob
    else:
        return "Damaged", prob

# ==============================
# Detection Function
# ==============================
def detect(source, window_name):
    cap = cv2.VideoCapture(source)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = detector(frame, verbose=False)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Crop detected region
                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                # Classify using your model
                label, prob = classify_crop(crop)

                # Choose color
                color = (0,255,0) if label == "Undamaged" else (0,0,255)

                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} ({prob:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2)

        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyWindow(window_name)

# ==============================
# Sources
# ==============================
webcam_source = 0
esp32_source = "http://192.168.1.100:81/stream"  # change this

# ==============================
# Threads
# ==============================
t1 = threading.Thread(target=detect, args=(webcam_source, "Webcam"))
t2 = threading.Thread(target=detect, args=(esp32_source, "ESP32-CAM"))

t1.start()
t2.start()

t1.join()
t2.join()

cv2.destroyAllWindows()