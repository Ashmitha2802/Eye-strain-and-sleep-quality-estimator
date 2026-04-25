from flask import Flask, render_template, request, redirect, flash, session, Response, send_file
import mysql.connector
import cv2
import mediapipe as mp
import time
import joblib
import os
import pandas as pd
import io
import pdfplumber
import re
from werkzeug.utils import secure_filename
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from src.background_monitor import run_background_monitor



app = Flask(__name__)
app.secret_key = "sleep_secret_key"

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)



model = joblib.load("models/sleep_hybrid_model.pkl")
label_encoder = joblib.load("models/hybrid_label_encoder.pkl")

live_result = None



def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="Anvii@2602",
        database="sleep_monitor"
    )



@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM users WHERE username=%s AND password=%s",
                    (username, password))
        user = cur.fetchone()
        cur.close()
        conn.close()

        if not user:
            flash("Invalid username or password", "error")
            return render_template("login.html")

        session["user_id"] = user["id"]
        session["username"] = user["username"]

        return redirect("/medical-profile")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")





@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        cur = conn.cursor(dictionary=True)

        
        cur.execute("SELECT * FROM users WHERE username=%s", (username,))
        existing = cur.fetchone()

        if existing:
            flash("Username already exists", "error")
            return render_template("signup.html")

        
        cur.execute(
            "INSERT INTO users (username, password) VALUES (%s, %s)",
            (username, password)
        )

        conn.commit()
        cur.close()
        conn.close()

        flash("Account created successfully! Please login.", "success")
        return redirect("/")

    return render_template("signup.html")






@app.route("/medical-profile", methods=["GET", "POST"])
def medical_profile():
    if "user_id" not in session:
        return redirect("/")

    conn = get_db()
    cur = conn.cursor(dictionary=True)

    cur.execute("SELECT * FROM patient_profile WHERE patient_id=%s",
                (session["user_id"],))
    profile = cur.fetchone()

    if request.method == "POST":
        age = request.form["age"]
        gender = request.form["gender"]
        issues = request.form["medical_issues"]
        meds = request.form["medications"]

        if profile:
            cur.execute("""
                UPDATE patient_profile
                SET age=%s, gender=%s,
                    medical_issues=%s, medications=%s
                WHERE patient_id=%s
            """, (age, gender, issues, meds, session["user_id"]))
        else:
            cur.execute("""
                INSERT INTO patient_profile
                (patient_id, age, gender, medical_issues, medications)
                VALUES (%s,%s,%s,%s,%s)
            """, (session["user_id"], age, gender, issues, meds))

        conn.commit()
        cur.close()
        conn.close()
        return redirect("/upload-documents")

    cur.close()
    conn.close()
    return render_template("medical_profile.html", profile=profile)




@app.route("/upload-documents", methods=["GET", "POST"])
def upload_documents():
    if "user_id" not in session:
        return redirect("/")

    conn = get_db()
    cur = conn.cursor(dictionary=True)

   
    cur.execute("""
        SELECT * FROM medical_documents
        WHERE patient_id=%s
        LIMIT 1
    """, (session["user_id"],))

    existing_doc = cur.fetchone()

    if request.method == "POST":

       
        if request.form.get("skip"):
            cur.close()
            conn.close()
            return redirect("/dashboard")

        file = request.files.get("document")

        if not file or file.filename == "":
            flash("No file selected", "error")
            return redirect("/upload-documents")

        filename = secure_filename(file.filename)

        
        path = os.path.join(os.getcwd(), UPLOAD_FOLDER, filename)
        file.save(path)

        
        extracted_text = ""

        if filename.lower().endswith(".pdf") and os.path.exists(path):
            extracted_text = extract_text_from_pdf(path)

       
        findings = analyze_medical_report(extracted_text)
        powers = extract_eye_power(extracted_text)
        feedback_list = generate_feedback(findings, powers)

        feedback_text = " ".join(feedback_list)

        
        if existing_doc:
            old_path = existing_doc["file_path"]
            if old_path and os.path.exists(old_path):
                os.remove(old_path)

            cur.execute("""
                DELETE FROM medical_documents
                WHERE patient_id=%s
            """, (session["user_id"],))

        
        cur.execute("""
            INSERT INTO medical_documents
            (patient_id, file_name, file_path, feedback)
            VALUES (%s, %s, %s, %s)
        """, (
            session["user_id"],
            filename,
            path,
            feedback_text
        ))

        conn.commit()
        cur.close()
        conn.close()

        flash("Document uploaded and analyzed successfully!", "success")
        return redirect("/dashboard")

    cur.close()
    conn.close()

    return render_template(
        "upload_documents.html",
        existing_doc=existing_doc
    )



def extract_text_from_pdf(filepath):
    text = ""
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text



def analyze_medical_report(text):
    text = text.lower()
    findings = []

    keyword_patterns = {
    "Myopia": [r"myopia", r"near[-\s]?sighted"],
    "Hypermetropia": [r"hypermetropia", r"far[-\s]?sighted"],
    "Astigmatism": [r"astigmatism"],

    "Dry Eye Syndrome": [
        r"dry eye",
        r"eye dryness",
        r"ocular dryness"
    ],

    "Eye Fatigue": [
        r"eye fatigue",
        r"eye strain",
        r"visual fatigue",
        r"ocular fatigue",
        r"digital eye strain",
        r"screen fatigue",
        r"eye tiredness",
        r"eye discomfort",
        r"visual strain",
        r"computer vision syndrome",
        r"\bcvs\b"
    ],

    "Glaucoma": [r"glaucoma", r"increased eye pressure"],
    "Cataract": [r"cataract", r"lens opacity"]
}

    negations = ["no", "not", "without", "negative for"]

    for condition, patterns in keyword_patterns.items():
        for pattern in patterns:

            matches = re.finditer(pattern, text)

            for match in matches:
                start = max(match.start() - 20, 0)
                context = text[start:match.start()]

                if not any(neg in context for neg in negations):
                    findings.append(condition)
                    break

    return findings



def extract_eye_power(text):
    powers = re.findall(r'[-+]?\d+\.\d+', text)
    return powers



def generate_feedback(findings, powers):
    feedback = []

    if "Myopia" in findings:
        feedback.append(
            "Myopia detected. Maintain 50-70 cm screen distance and avoid sitting too close to screens."
        )

    if "Hypermetropia" in findings:
        feedback.append(
            "Hypermetropia detected. Ensure proper lighting while reading and avoid prolonged near work."
        )

    if "Astigmatism" in findings:
        feedback.append(
            "Astigmatism detected. Use prescribed cylindrical lenses and avoid excessive screen exposure."
        )

    if "Dry Eye Syndrome" in findings:
        feedback.append(
            "Dry Eye Syndrome detected. Blink frequently, stay hydrated, and use artificial tears if prescribed."
        )

    if "Computer Vision Syndrome" in findings:
        feedback.append(
            "Computer Vision Syndrome detected. Follow the 20-20-20 rule and reduce continuous screen time."
        )

    if "Eye Fatigue" in findings:
        feedback.append(
            "Eye Fatigue detected. Take regular breaks and adjust screen brightness appropriately."
        )

    
    if "Glaucoma" in findings:
        feedback.append(
            "Glaucoma mentioned in report. Regular eye checkups and strict medication adherence are necessary."
        )

    if "Cataract" in findings:
        feedback.append(
            "Cataract detected. Consult an ophthalmologist for evaluation and possible treatment options."
        )

    
    if powers:
        feedback.append(
            f"Detected eye power values: {', '.join(powers)}. Wear prescribed glasses regularly."
        )

    
    if not feedback:
        feedback.append(
            "No major eye conditions detected. Maintain healthy screen habits and proper sleep hygiene."
        )

    return feedback




@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect("/")
    return render_template("dashboard.html")




@app.route("/monitor/<int:minutes>")
def monitor(minutes):
    if "user_id" not in session:
        return redirect("/")
    return render_template("monitor.html",
                           duration=minutes * 60,
                           minutes=minutes)


@app.route("/live-finish/<int:minutes>")
def live_finish(minutes):
    global live_result
    if "user_id" not in session:
        return redirect("/")
    return render_template("result.html", result=live_result)



def gen_frames(duration):
    global live_result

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

    start_time = time.time()

    
    BLINK_THRESHOLD = 0.02
    YAWN_RATIO_THRESHOLD = 0.35
    NOSE = 1
    CHIN = 152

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

        
        if not results.multi_face_landmarks:
            sleep_quality = "No one in front of camera"
            blink_rate = 0
            eye_close_time = 0
            blink_count = 0
            total_eye_closed_time = 0
            yawn_count = 0

        
        elif len(results.multi_face_landmarks) > 1:
            sleep_quality = "Multiple Users Detected"
            blink_rate = 0
            eye_close_time = 0
            blink_count = 0
            total_eye_closed_time = 0
            yawn_count = 0

            cv2.putText(frame,
                        "Multiple Users Detected!",
                        (20, 150),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2)

        
        else:
            face = results.multi_face_landmarks[0]

            
            h, w, _ = frame.shape
            xs = [lm.x for lm in face.landmark]
            face_width = (max(xs) - min(xs)) * w
            face_ratio = face_width / w

            if face_ratio < 0.25:
                sleep_quality = "Distance Not Suitable"
                blink_rate = 0
                eye_close_time = 0
                valid_distance = False

            elif face_ratio > 0.55:
                sleep_quality = "Distance Not Suitable"
                blink_rate = 0
                eye_close_time = 0
                valid_distance = False

            else:
                valid_distance = True

            
            if not valid_distance:
                cv2.putText(frame,
                            "Adjust Sitting Distance (40-70 cm)",
                            (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2)
            else:
                cv2.putText(frame,
                            "Normal Sitting Distance",
                            (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 255, 0),
                            2)

            
            if valid_distance:

                
                eye_distance = abs(face.landmark[159].y - face.landmark[145].y)

                if eye_distance < BLINK_THRESHOLD:
                    blink_frames += 1
                else:
                    if blink_frames >= 1:
                        blink_count += 1
                        
                        total_eye_closed_time += blink_frames * (elapsed / (elapsed * 30 if elapsed > 0 else 30))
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

        
        cv2.putText(frame,
                    f"Blink Rate: {blink_rate:.1f}/min",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2)

        cv2.putText(frame,
                    f"Sleep Quality: {sleep_quality}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 0),
                    2)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               frame +
               b"\r\n")

    cap.release()

    
    live_result = {
        "sleep_quality": sleep_quality,
        "blink_rate": round(blink_rate, 2),
        "yawn_level": yawn_count,
        "eye_close_time": round(eye_close_time, 2)
    }


@app.route("/video_feed/<int:minutes>")
def video_feed(minutes):
    return Response(
        gen_frames(minutes * 60),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )




@app.route("/start_background/<int:minutes>")
def start_background(minutes):
    if "user_id" not in session:
        return redirect("/")

    
    result = run_background_monitor(
        minutes * 60,
        session["user_id"],
        model,
        label_encoder,
        get_db
    )

    
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO sleep_reports
        (user_id, blink_rate, eye_close_time, sleep_quality)
        VALUES (%s, %s, %s, %s)
    """, (
        session["user_id"],
        result.get("blink_rate", 0),
        result.get("eye_close_time", 0),
        result.get("sleep_quality", "Unknown")
    ))

    conn.commit()
    cur.close()
    conn.close()

    return render_template(
        "result.html",
        result=result
    )
    


@app.route("/report")
def report():
    if "user_id" not in session:
        return redirect("/")

    conn = get_db()
    cur = conn.cursor(dictionary=True)

    cur.execute("""
    SELECT DATE(created_at) AS date,
           AVG(blink_rate) AS blink_rate,
           AVG(eye_close_time) AS eye_close_time,
           MAX(sleep_quality) AS sleep_quality
    FROM sleep_reports
    WHERE user_id=%s
      AND DATE(created_at) >= CURDATE() - INTERVAL 6 DAY
    GROUP BY DATE(created_at)
    ORDER BY date ASC
    """, (session["user_id"],))

    records = cur.fetchall()
    records.reverse()

    cur.execute("""
        SELECT medical_issues
        FROM patient_profile
        WHERE patient_id=%s
    """, (session["user_id"],))

    profile = cur.fetchone()

    cur.execute("""
        SELECT feedback
        FROM medical_documents
        WHERE patient_id=%s
    """, (session["user_id"],))

    doc = cur.fetchone()
    doc_feedback = doc["feedback"] if doc and doc["feedback"] else ""

    cur.close()
    conn.close()

    if not records:
        return render_template(
            "report.html",
            records=[],
            no_data=True,
            risk_level=None,
            recommendation=None
        )

    blink_values = [r["blink_rate"] or 0 for r in records]
    eye_values = [r["eye_close_time"] or 0 for r in records]

    avg_blink = sum(blink_values) / len(blink_values)
    avg_eye = sum(eye_values) / len(eye_values)

    if avg_eye > 3 or avg_blink > 25:
        risk_score = 2
    elif avg_eye > 2 or avg_blink > 20:
        risk_score = 1
    else:
        risk_score = 0

    medical_score = 0
    medical_reasons = []

    issues = ""
    if profile and profile["medical_issues"]:
        issues = profile["medical_issues"].lower()

    neg_words = ["no", "not", "without"]

    def has_condition(condition):
        if condition in issues:
            for neg in neg_words:
                if f"{neg} {condition}" in issues:
                    return False
            return True
        return False

    if has_condition("insomnia"):
        medical_score += 1
        medical_reasons.append("insomnia")

    if has_condition("headache"):
        medical_score += 1
        medical_reasons.append("frequent headaches")

    if has_condition("eye strain"):
        medical_score += 1
        medical_reasons.append("existing eye strain")

    final_score = risk_score + medical_score

    medical_text = ""

    if medical_reasons:
        medical_text += (
            "Based on your medical history ("
            + ", ".join(medical_reasons)
            + "), "
        )

    if doc_feedback:
        medical_text += (
            "Your uploaded eye report suggests: "
            + doc_feedback + ". "
        )

    if final_score >= 3:
        risk_level = "High"
        recommendation = (
            medical_text +
            "Your eye health risk is HIGH. Reduce screen exposure immediately, "
            "improve sleep hygiene, and consult an eye specialist."
        )

    elif final_score >= 1:
        risk_level = "Moderate"
        recommendation = (
            medical_text +
            "Your risk level is MODERATE. Follow the 20-20-20 rule, maintain "
            "a proper sleep schedule, and take regular screen breaks."
        )

    else:
        risk_level = "Low"
        recommendation = (
            medical_text +
            "Your current eye health risk is LOW. Maintain healthy screen "
            "habits and proper sleep routine."
        )

    return render_template(
        "report.html",
        records=records,
        no_data=False,
        risk_level=risk_level,
        recommendation=recommendation
    )


@app.route("/download-report")
def download_report():
    if "user_id" not in session:
        return redirect("/")

    conn = get_db()
    cur = conn.cursor(dictionary=True)

    cur.execute("""
        SELECT DATE(created_at) AS date,
               blink_rate,
               eye_close_time,
               sleep_quality
        FROM sleep_reports
        WHERE user_id=%s
        ORDER BY created_at DESC
        LIMIT 7
    """, (session["user_id"],))

    records = cur.fetchall()
    cur.close()
    conn.close()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)
    elements = []

    styles = getSampleStyleSheet()
    elements.append(Paragraph("Sleep & Eye Health Report", styles["Title"]))
    elements.append(Spacer(1, 0.3 * inch))

    data = [["Date", "Blink Rate", "Eye Close", "Quality"]]

    for r in records:
        data.append([
            str(r["date"]),
            str(r["blink_rate"]),
            str(r["eye_close_time"]),
            r["sleep_quality"]
        ])

    elements.append(Table(data))
    doc.build(elements)

    buffer.seek(0)

    return send_file(buffer,
                     as_attachment=True,
                     download_name="Sleep_Report.pdf",
                     mimetype="application/pdf")


if __name__ == "__main__":
    app.run(debug=True)

