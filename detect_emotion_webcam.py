import cv2
import numpy as np
from tensorflow.keras.models import model_from_json

# ---------------- LOAD MODEL ----------------
json_file = open("emotion_model.json", "r")
loaded_model_json = json_file.read()
json_file.close()

emotion_model = model_from_json(loaded_model_json)
emotion_model.load_weights("emotion_model.h5")

print("Model loaded successfully!")

# ---------------- EMOTION LABELS ----------------
emotion_dict = {
    0: "Angry",
    1: "Disgusted",
    2: "Fearful",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprised"
}

# ---------------- FACE DETECTOR ----------------
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- WEBCAM ----------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48,48))
        roi_gray = roi_gray / 255.0
        roi_gray = roi_gray.reshape(1,48,48,1)

        prediction = emotion_model.predict(roi_gray)
        emotion_label = emotion_dict[np.argmax(prediction)]

        cv2.putText(
            frame,
            emotion_label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,0,255),
            2
        )

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
