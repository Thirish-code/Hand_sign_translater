import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model('best_model.h5')

# Class labels
classes = ['A','B','C','D','E','F','G','H','I','J','K','L','M',
           'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
           'del','nothing','space']

# Start webcam
cap = cv2.VideoCapture(0)

print("webcam started! Press 'Q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Draw region of interest box
    x1, y1, x2, y2 = 100, 100, 400, 400
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, "Place hand here", (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # Crop and preprocess ROI
    roi = frame[y1:y2, x1:x2]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    roi_resized = cv2.resize(roi_rgb, (64, 64))
    roi_normalized = roi_resized / 255.0
    roi_input = np.expand_dims(roi_normalized, axis=0)

    # Predict
    prediction = model.predict(roi_input, verbose=0)
    confidence = np.max(prediction) * 100
    predicted_class = classes[np.argmax(prediction)]

    # Display prediction
    label = f"{predicted_class} ({confidence:.1f}%)"
    cv2.putText(frame, label, (x1, y2+40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (0, 0, 255), 3)

    # Show frame
    cv2.imshow('ASL Hand Sign Translator', frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()