import cv2
import numpy as np
import os
import pandas as pd
from datetime import datetime
import pyttsx3

# Initialize voice engine
engine = pyttsx3.init()
engine.setProperty('rate', 160)

# Load recognizer and trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer.yml')

# Load face cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Create attendance folder if not exists
if not os.path.exists('attendance'):
    os.makedirs('attendance')

# Create daily attendance file
today = datetime.now().strftime('%Y-%m-%d')
attendance_file = f'attendance/attendance_{today}.csv'

# Create new CSV if not exists
if not os.path.exists(attendance_file):
    df = pd.DataFrame(columns=['Name', 'Time'])
    df.to_csv(attendance_file, index=False)

# Start webcam
cam = cv2.VideoCapture(0)
font = cv2.FONT_HERSHEY_SIMPLEX

# Your name-ID mapping (you can add more)
names = {1: 'Hasan'}

recognized_today = set()  # avoid repeating greetings

print("📷 Face recognition started. Press ESC to exit.")

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence < 60:
            name = names.get(id_, "Unknown")

            if name not in recognized_today:
                recognized_today.add(name)
                current_time = datetime.now().strftime('%H:%M:%S')

                # Save attendance
                df = pd.read_csv(attendance_file)
                new_entry = pd.DataFrame([[name, current_time]], columns=['Name', 'Time'])
                df = pd.concat([df, new_entry], ignore_index=True)
                df.to_csv(attendance_file, index=False)

                # Voice greeting
                engine.say(f"Welcome {name}!")
                engine.runAndWait()

            color = (0, 255, 0)
            label = f"{name} ({round(100 - confidence)}%)"
        else:
            name = "Unknown"
            color = (0, 0, 255)
            label = "Unknown"

        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(img, label, (x, y-10), font, 0.8, color, 2)

    cv2.imshow('Attendance System', img)

    if cv2.waitKey(1) == 27:  # ESC key to exit
        break

cam.release()
cv2.destroyAllWindows()
