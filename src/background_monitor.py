import cv2
import mediapipe as mp
import time
import pandas as pd
import numpy as np   # or import properly

def run_background_monitor(duration, user_id, model, label_encoder, get_db):

    cap = cv2.VideoCapture(0)

    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=5,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    blink_count = 0
    blink_frames = 0
    total_eye_closed_time = 0
    yawn_count = 0
    yawn_flag = False

    blink_rate = 0
    eye_close_time = 0

    BLINK_THRESHOLD = 0.02
    YAWN_RATIO_THRESHOLD = 0.35
    NOSE = 1
    CHIN = 152

    start_time = time.time()
    sleep_quality = "No one in front of camera"

    while True:
        elapsed = time.time() - start_time
        if elapsed >= duration:
            break

        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        # -------- NO FACE --------
        if not results.multi_face_landmarks:
            sleep_quality = "No one in front of camera"
            blink_rate = 0
            eye_close_time = 0
            blink_count = 0
            total_eye_closed_time = 0
            yawn_count = 0
            continue

        # -------- MULTIPLE FACE --------
        elif len(results.multi_face_landmarks) > 1:
            sleep_quality = "Multiple Users Detected"
            blink_rate = 0
            eye_close_time = 0
            blink_count = 0
            total_eye_closed_time = 0
            yawn_count = 0
            continue

        # -------- SINGLE FACE --------
        else:
            face = results.multi_face_landmarks[0]

            h, w, _ = frame.shape
            xs = [lm.x for lm in face.landmark]
            face_width = (max(xs) - min(xs)) * w
            face_ratio = face_width / w

            # Distance check
            if face_ratio < 0.25 or face_ratio > 0.55:
                sleep_quality = "Distance Not Suitable"
                blink_rate = 0
                eye_close_time = 0
                continue

            # -------- BLINK --------
            eye_distance = abs(face.landmark[159].y - face.landmark[145].y)

            if eye_distance < BLINK_THRESHOLD:
                blink_frames += 1
            else:
                if blink_frames >= 1:
                    blink_count += 1
                    total_eye_closed_time += blink_frames * (1 / 30)
                blink_frames = 0

            # -------- YAWN --------
            upper = face.landmark[13]
            lower = face.landmark[14]
            nose = face.landmark[NOSE]
            chin = face.landmark[CHIN]

            mouth_ratio = abs(upper.y - lower.y) / abs(nose.y - chin.y)

            if mouth_ratio > YAWN_RATIO_THRESHOLD:
                if not yawn_flag:
                    yawn_count += 1
                    yawn_flag = True
            else:
                yawn_flag = False

            # -------- METRICS --------
            blink_rate = (blink_count / elapsed) * 60 if elapsed > 0 else 0
            eye_close_time = (
                total_eye_closed_time / blink_count
                if blink_count > 0 else 0
            )

            features = pd.DataFrame(
                [[blink_rate, yawn_count, eye_close_time]],
                columns=["blink_rate", "yawn_count", "eye_close_time"]
            )

            pred = model.predict(features)[0]
            sleep_quality = label_encoder.inverse_transform([pred])[0]

    cap.release()

    # -------- FINAL RESULT --------
    final_result = {
        "sleep_quality": sleep_quality,
        "blink_rate": round(blink_rate, 2) if sleep_quality not in [
            "Multiple Users Detected",
            "No one in front of camera",
            "Distance Not Suitable"
        ] else 0,
        "yawn_level": yawn_count if sleep_quality not in [
            "Multiple Users Detected",
            "No one in front of camera",
            "Distance Not Suitable"
        ] else 0,
        "eye_close_time": round(eye_close_time, 2) if sleep_quality not in [
            "Multiple Users Detected",
            "No one in front of camera",
            "Distance Not Suitable"
        ] else 0
    }

    # -------- SAVE TO DATABASE --------
    if final_result["sleep_quality"] not in [
        "Multiple Users Detected",
        "No one in front of camera",
        "Distance Not Suitable"
    ]:
        conn = get_db()
        cur = conn.cursor()

        cur.execute("""
            INSERT INTO sleep_reports
            (user_id, blink_rate, eye_close_time, sleep_quality)
            VALUES (%s, %s, %s, %s)
        """, (
            user_id,
            final_result["blink_rate"],
            final_result["eye_close_time"],
            final_result["sleep_quality"]
        ))

        conn.commit()
        cur.close()
        conn.close()

    return final_result