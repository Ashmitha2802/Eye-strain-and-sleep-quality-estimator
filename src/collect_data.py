import cv2
import csv
import random
import time

cap = cv2.VideoCapture(0)

with open("../data/sleep_data.csv", "a", newline="") as file:
    writer = csv.writer(file)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 👉 TEMPORARY: simulate values (later replace with real blink/yawn)
        blink_rate = random.randint(15, 30)
        yawn_count = random.randint(0, 5)
        eye_close_time = round(random.uniform(2.0, 6.0), 2)

        if blink_rate < 20 and yawn_count < 2:
            sleep_quality = "Good"
        elif yawn_count < 4:
            sleep_quality = "Moderate"
        else:
            sleep_quality = "Poor"

        # 👉 CSV write INSIDE while
        writer.writerow([blink_rate, yawn_count, eye_close_time, sleep_quality])
        print("Data saved:", blink_rate, yawn_count, eye_close_time, sleep_quality)

        # Webcam display
        cv2.imshow("Collecting Data", frame)

        # Every 5 seconds one entry
        time.sleep(5)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
