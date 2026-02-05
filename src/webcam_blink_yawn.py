import cv2
import mediapipe as mp
import time

# --------------------
# Webcam & MediaPipe
# --------------------
cap = cv2.VideoCapture(0)

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)
mp_draw = mp.solutions.drawing_utils

# --------------------
# Counters & States
# --------------------
blink_count = 0
blink_frames = 0
yawn_count = 0
yawn_flag = False   # 🔥 IMPORTANT

start_time = time.time()

# --------------------
# Thresholds
# --------------------
BLINK_THRESHOLD = 0.015
YAWN_RATIO_THRESHOLD = 0.35   # 🔥 RATIO based (VERY IMPORTANT)

# Face reference landmarks
NOSE = 1
CHIN = 152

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

            # ---------- YAWN DETECTION (FINAL FIX) ----------
            upper_lip = face.landmark[13]
            lower_lip = face.landmark[14]
            nose = face.landmark[NOSE]
            chin = face.landmark[CHIN]

            mouth_open = abs(upper_lip.y - lower_lip.y)
            face_height = abs(nose.y - chin.y)

            if face_height > 0:
                mouth_ratio = mouth_open / face_height
            else:
                mouth_ratio = 0

            if mouth_ratio > YAWN_RATIO_THRESHOLD:
                if not yawn_flag:
                    yawn_count += 1
                    yawn_flag = True
            else:
                yawn_flag = False

            mp_draw.draw_landmarks(frame, face, mp_face.FACEMESH_CONTOURS)

    # --------------------
    # Blink Rate
    # --------------------
    elapsed = time.time() - start_time
    blink_rate = (blink_count / elapsed) * 60 if elapsed > 0 else 0

    # --------------------
    # Sleep Quality
    # --------------------
    if blink_rate < 10 and yawn_count == 0:
        sleep_quality = "Good"
    elif blink_rate < 20 or yawn_count == 1:
        sleep_quality = "Moderate"
    else:
        sleep_quality = "Poor"

    # --------------------
    # Display
    # --------------------
    cv2.putText(frame, f"Blink Rate: {blink_rate:.1f}/min",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # cv2.putText(frame, f"Yawn Count: {yawn_count}",
    #             (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.putText(frame, f"Sleep Quality: {sleep_quality}",
                (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

    cv2.imshow("AI Eye Strain & Sleep Quality Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
