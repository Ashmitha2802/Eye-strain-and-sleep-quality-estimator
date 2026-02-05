import cv2
import mediapipe as mp
import time
import pandas as pd
import joblib
import mysql.connector

# ---------------- LOAD MODEL ----------------
model = joblib.load("models/sleep_rf_model.pkl")

# ---------------- MYSQL CONNECTION ----------------
def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="Anvii@2602",
        database="sleep_monitor"
    )

# ---------------- SAVE TO MYSQL ----------------
def save_to_db(user_id, blink_rate, yawn_level, eye_close_time, sleep_quality):
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO sleep_reports
        (user_id, blink_rate, yawn_level, eye_close_time, sleep_quality)
        VALUES (%s, %s, %s, %s, %s)
    """, (user_id, blink_rate, yawn_level, eye_close_time, sleep_quality))

    conn.commit()
    cur.close()
    conn.close()

# ---------------- BACKGROUND MONITOR ----------------
def run_background_monitor(duration, user_id):
    cap = cv2.VideoCapture(0)

    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(refine_landmarks=True)

    blink_count = 0
    blink_frames = 0
    yawn_count = 0
    yawn_flag = False

    start_time = time.time()
    BLINK_THRESHOLD = 0.015
    YAWN_THRESHOLD = 0.04

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        elapsed = time.time() - start_time
        if elapsed >= duration:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        if result.multi_face_landmarks:
            for face in result.multi_face_landmarks:

                # -------- BLINK --------
                top = face.landmark[159]
                bottom = face.landmark[145]
                if abs(top.y - bottom.y) < BLINK_THRESHOLD:
                    blink_frames += 1
                else:
                    if blink_frames >= 2:
                        blink_count += 1
                    blink_frames = 0

                # -------- YAWN --------
                upper = face.landmark[13]
                lower = face.landmark[14]

                if abs(upper.y - lower.y) > YAWN_THRESHOLD:
                    if not yawn_flag:
                        yawn_count += 1
                        yawn_flag = True
                else:
                    yawn_flag = False

    cap.release()

    # ---------------- CALCULATIONS ----------------
    blink_rate = (blink_count / elapsed) * 60 if elapsed > 0 else 0
    eye_close_time = elapsed / (blink_count + 1)

    if yawn_count <= 1:
        yawn_level = "Low"
    elif yawn_count <= 3:
        yawn_level = "Moderate"
    else:
        yawn_level = "High"

    features = pd.DataFrame(
        [[blink_rate, yawn_count, eye_close_time]],
        columns=["blink_rate", "yawn_count", "eye_close_time"]
    )

    prediction = model.predict(features)[0]

    # ---------------- SAVE RESULT ----------------
    save_to_db(
        user_id,
        round(blink_rate, 2),
        yawn_level,
        round(eye_close_time, 2),
        prediction
    )

    return {
        "sleep_quality": prediction,
        "blink_rate": round(blink_rate, 2),
        "yawn_level": yawn_level,
        "eye_close_time": round(eye_close_time, 2)
    }
