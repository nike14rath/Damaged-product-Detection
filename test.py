import tensorflow as tf
import numpy as np
import cv2
import urllib.request

IMG_SIZE = 224

# ==============================
# Load your trained model
# ==============================
model = tf.keras.models.load_model("damage_detection_model.keras")

# ==============================
# BOX DETECTION FUNCTION
# ==============================
def detect_box(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5,5), 0)

    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Dilate edges to make shapes stronger
    kernel = np.ones((5,5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    # Sort contours by area (largest first)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Ignore small noise
        if area < 5000:
            continue

        # Approximate shape
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        # Check for rectangle (4 sides)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            return x, y, w, h

    return None

# ==============================
# STREAM (ESP32-CAM)
# ==============================
stream_url = "http://192.168.1.100:81/stream"  # CHANGE THIS
stream = urllib.request.urlopen(stream_url)

bytes_data = b''

print("Starting BOX detection... Press ESC to exit")

# ==============================
# REAL-TIME LOOP
# ==============================
while True:
    bytes_data += stream.read(1024)

    a = bytes_data.find(b'\xff\xd8')
    b = bytes_data.find(b'\xff\xd9')

    if a != -1 and b != -1:
        jpg = bytes_data[a:b+2]
        bytes_data = bytes_data[b+2:]

        frame = cv2.imdecode(
            np.frombuffer(jpg, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if frame is None:
            continue

        frame = cv2.resize(frame, (640, 480))

        bbox = detect_box(frame)

        if bbox is not None:
            x, y, w, h = bbox

            # Draw bounding box
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

            # Crop detected box
            box = frame[y:y+h, x:x+w]

            try:
                box_resized = cv2.resize(box, (IMG_SIZE, IMG_SIZE))
            except:
                continue

            img_array = box_resized / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array, verbose=0)
            prob = prediction[0][0]

            if prob > 0.5:
                label = "Undamaged"
                color = (0,255,0)
            else:
                label = "Damaged"
                color = (0,0,255)

            # Put label
            cv2.putText(frame, f"{label} ({prob:.2f})",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2)

        cv2.imshow("Box Damage Detection", frame)

        if cv2.waitKey(1) == 27:  # ESC
            break

cv2.destroyAllWindows()