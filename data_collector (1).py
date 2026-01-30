##################################### ".\.venv310\Scripts\python.exe" ".\data_collector.py"    #####################################


import os
import cv2
import time
import face_recognition
import datetime
from tkinter import Tk, simpledialog, messagebox

# ---------------- CONFIG ----------------
DATASET_DIR = "dataset"
AUTO_CAPTURE_COUNT = 35
AUTO_CAPTURE_DELAY = 0.25  # seconds
CAMERA_INDEX = 0

os.makedirs(DATASET_DIR, exist_ok=True)

# ---------------- INPUT UI ----------------
root = Tk()
root.withdraw()

name = simpledialog.askstring("Input", "Enter Name:")
dept = simpledialog.askstring("Input", "Enter Department:")

if not name or not dept:
    messagebox.showerror("Error", "Name and Department required.")
    exit()

# Normalize
name_clean = "".join(c for c in name if c.isalnum()).lower()
dept_clean = "".join(c for c in dept if c.isalnum()).lower()

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

messagebox.showinfo(
    "Auto Capture",
    f"Capturing {AUTO_CAPTURE_COUNT} face images.\n\n"
    "✔ Look straight\n✔ Move slightly\n✔ Good lighting\n\n"
    "Press ESC to cancel."
)

saved = 0
last_time = 0

while saved < AUTO_CAPTURE_COUNT:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = face_recognition.face_locations(rgb, model="hog")

    display = frame.copy()

    if faces:
        top, right, bottom, left = faces[0]
        cv2.rectangle(display, (left, top), (right, bottom), (0, 255, 0), 2)

        now = time.time()
        if now - last_time >= AUTO_CAPTURE_DELAY:
            face_img = frame[top:bottom, left:right]
            if face_img.size > 0:
                filename = f"{name_clean}_{dept_clean}_{saved+1}.jpg"
                path = os.path.join(DATASET_DIR, filename)
                cv2.imwrite(path, face_img)
                saved += 1
                last_time = now

        cv2.putText(
            display,
            f"Capturing {saved}/{AUTO_CAPTURE_COUNT}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )
    else:
        cv2.putText(
            display,
            "No face detected",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("Dataset Collection", display)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

messagebox.showinfo("Done", f"Captured {saved} images for {name.title()} ({dept.upper()})")
