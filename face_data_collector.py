import cv2
import os

# Create dataset folder if not exists
if not os.path.exists('dataset'):
    os.makedirs('dataset')

# Initialize camera
cam = cv2.VideoCapture(0)
detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

user_id = input('Enter numeric ID (e.g., 1 for Hasan): ')
name = input('Enter your name (e.g., Hasan): ')
sample_count = 0

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        sample_count += 1
        cv2.imwrite(f"dataset/User.{user_id}.{sample_count}.jpg", gray[y:y+h, x:x+w])
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(img, str(sample_count), (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('Capturing Faces', img)

    if cv2.waitKey(1) == 27 or sample_count >= 50:  # ESC or 50 images
        break

cam.release()
cv2.destroyAllWindows()

print("✅ Face data collected successfully! Images saved in 'dataset/' folder.")
