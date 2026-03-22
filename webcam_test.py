import cv2
import numpy as np
from tensorflow.keras.models import load_model

# -------- LOAD MODEL --------
model = load_model("drowsiness_model_fixed.h5")

# -------- SETTINGS --------
img_size = 64

# -------- START WEBCAM --------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for model
    img = cv2.resize(frame, (img_size, img_size))
    img = img / 255.0
    img = np.reshape(img, (1, img_size, img_size, 3))

    # Prediction
    pred = model.predict(img)[0][0]

    if pred > 0.5:
        label = "Drowsy 😴"
        color = (0, 0, 255)
    else:
        label = "Not Drowsy 🙂"
        color = (0, 255, 0)

    # Display text
    cv2.putText(frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Drowsiness Detection", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()