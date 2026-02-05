import cv2
import mediapipe as mp
import time
import joblib
import numpy as np

# --------------------
# Load ML Model
# --------------------
model = joblib.load("../models/sleep_rf_model.pkl")

# --------------------
# Webcam & MediaPipe
# --------------------
cap = cv2.VideoCapture(0)

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)
mp_draw = mp.solutions.drawing_utils

# --------------------
# Counters & Timers
# --------------------
blink_count = 0
yawn_count = 0
blink_frames = 0
yawn_frames = 0

start_time = time.time()
last_prediction_time = 0
sleep_quality = "Detecting..."

# --------------------
# Thresholds
# --------------------
BLINK_THRESHOLD = 0.015
YAWN_THRESHOLD = 0.04
YAWN_FRAME_THRESHOLD = 18      # 🔥 IMPORTANT FIX
YAWN_COOLDOWN = 2              # seconds
last_yawn_time = 0

# --------------------
# Webcam Loop
# --------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face in results.multi_face_landmarks:

            # ---------- BLINK DETECTION ----------
            top_eye = face.landmark[159]
            bottom_eye = face.landmark[145]
            eye_dist = abs(top_eye.y - bottom_eye.y)

            if eye_dist < BLINK_THRESHOLD:
                blink_frames += 1
            else:
                if blink_frames >= 2:
                    blink_count += 1
                blink_frames = 0

            # ---------- YAWN DETECTION (FIXED) ----------
            upper_lip = face.landmark[13]
            lower_lip = face.landmark[14]
            mouth_dist = abs(upper_lip.y - lower_lip.y)

            if mouth_dist > YAWN_THRESHOLD:
                yawn_frames += 1
            else:
                if (
                    yawn_frames >= YAWN_FRAME_THRESHOLD and
                    time.time() - last_yawn_time > YAWN_COOLDOWN
                ):
                    yawn_count += 1
                    last_yawn_time = time.time()
                yawn_frames = 0

            mp_draw.draw_landmarks(
                frame, face, mp_face.FACEMESH_CONTOURS
            )

    # --------------------
    # Feature Calculation
    # --------------------
    elapsed = time.time() - start_time
    blink_rate = (blink_count / elapsed) * 60 if elapsed > 0 else 0
    eye_close_time = blink_frames * 0.1  # approx seconds

    # --------------------
    # ML Prediction (every 3 sec)
    # --------------------
    if time.time() - last_prediction_time > 3:
        features = np.array([[blink_rate, yawn_count, eye_close_time]])
        sleep_quality = model.predict(features)[0]
        last_prediction_time = time.time()

    # --------------------
    # Display
    # --------------------
    cv2.putText(frame, f"Blink Rate: {blink_rate:.1f} / min",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # cv2.putText(frame, f"Yawn Count: {yawn_count}",
    #             (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.putText(frame, f"Sleep Quality: {sleep_quality}",
                (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

    cv2.imshow("AI Eye Strain & Sleep Quality Monitor", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
