import tensorflow as tf
import numpy as np
import cv2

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

    # Reduce noise
    blurred = cv2.GaussianBlur(gray, (5,5), 0)

    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Strengthen edges
    kernel = np.ones((5,5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    # Sort largest first
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area < 5000:  # ignore noise
            continue

        # Approx shape
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        # Check rectangle shape
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            return x, y, w, h

    return None

# ==============================
# WEBCAM START
# ==============================
cap = cv2.VideoCapture(0)

print("Starting webcam detection... Press ESC to exit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to access webcam")
        break

    frame = cv2.resize(frame, (640, 480))

    bbox = detect_box(frame)

    if bbox is not None:
        x, y, w, h = bbox

        # Draw box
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

        # Show result
        cv2.putText(frame, f"{label} ({prob:.2f})",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2)

    cv2.imshow("Webcam Box Damage Detection", frame)

    # ESC key to exit
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()