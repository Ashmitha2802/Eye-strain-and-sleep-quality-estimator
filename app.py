from flask import Flask, render_template, request, redirect, flash, session, Response
import mysql.connector

import cv2
import mediapipe as mp
import time
import joblib
import numpy as np

from src.background_monitor import run_background_monitor

app = Flask(__name__)
app.secret_key = "sleep_secret_key"

# ---------------- MYSQL CONNECTION ----------------
def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",              # change if needed
        password="Anvii@2602", # change
        database="sleep_monitor"
    )

# ---------------- LOAD MODEL ----------------
model = joblib.load("models/sleep_rf_model.pkl")

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        cur = conn.cursor(dictionary=True)

        cur.execute(
            "SELECT * FROM users WHERE username=%s AND password=%s",
            (username, password)
        )
        user = cur.fetchone()

        cur.close()
        conn.close()

        if user:
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect("/dashboard")

        flash("Invalid username or password!", "error")

    return render_template("login.html")

# ---------------- SIGNUP ----------------
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        cur = conn.cursor()

        try:
            cur.execute(
                "INSERT INTO users (username, password) VALUES (%s, %s)",
                (username, password)
            )
            conn.commit()
            flash("Account created successfully!", "success")
            return redirect("/")
        except mysql.connector.errors.IntegrityError:
            flash("Username already taken!", "error")
        finally:
            cur.close()
            conn.close()

    return render_template("signup.html")

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect("/")
    return render_template("dashboard.html")

# ---------------- MONITOR PAGE ----------------
@app.route("/monitor")
def monitor():
    if "user_id" not in session:
        return redirect("/")
    return render_template("monitor.html")

# ---------------- BACKGROUND MONITOR ----------------
@app.route("/start_background/<int:minutes>")
def start_background(minutes):
    if "user_id" not in session:
        return redirect("/")

    result = run_background_monitor(minutes * 60, session["user_id"])

    tips = {
        "Good": "Your eye health is good 👍 Keep it up!",
        "Moderate": "Take breaks & blink consciously 👀",
        "Poor": "High eye strain 😴 Please rest & consult a professional."
    }

    return render_template(
        "result.html",
        result=result,
        tip=tips.get(result["sleep_quality"], "")
    )

# ---------------- REPORT ----------------
@app.route("/report")
def report():
    if "user_id" not in session:
        return redirect("/")

    conn = get_db()
    cur = conn.cursor(dictionary=True)

    cur.execute("""
        SELECT
            DATE(created_at) AS date,
            blink_rate,
            eye_close_time,
            sleep_quality
        FROM sleep_reports
        WHERE user_id = %s
        ORDER BY created_at DESC
        LIMIT 7
    """, (session["user_id"],))

    records = cur.fetchall()

    cur.close()
    conn.close()

    # ✅ IMPORTANT FIX
    if not records:
        return render_template(
            "report.html",
            records=[],
            no_data=True
        )

    return render_template(
        "report.html",
        records=records,
        no_data=False
    )


# ---------------- LIVE VIDEO FEED ----------------
def gen_frames():
    cap = cv2.VideoCapture(0)

    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(refine_landmarks=True)

    blink_count = 0
    blink_frames = 0
    yawn_count = 0
    yawn_flag = False

    start_time = time.time()

    BLINK_THRESHOLD = 0.015
    YAWN_RATIO_THRESHOLD = 0.35
    NOSE = 1
    CHIN = 152

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            for face in results.multi_face_landmarks:
                if abs(face.landmark[159].y - face.landmark[145].y) < BLINK_THRESHOLD:
                    blink_frames += 1
                else:
                    if blink_frames >= 2:
                        blink_count += 1
                    blink_frames = 0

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

        elapsed = time.time() - start_time
        blink_rate = (blink_count / elapsed) * 60 if elapsed > 0 else 0
        eye_close_time = blink_frames * 0.1

        features = np.array([[blink_rate, yawn_count, eye_close_time]])
        sleep_quality = model.predict(features)[0]

        cv2.putText(frame, f"Blink Rate: {blink_rate:.1f}/min",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, f"Sleep Quality: {sleep_quality}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

    cap.release()

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
