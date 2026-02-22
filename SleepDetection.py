import cv2
import time
import os
import pygame  # Using pygame for sound playback

# Initialize pygame mixer
pygame.mixer.init()

# Load alert sound
alert_sound = r"C:\Users\luvpi\OneDrive\Documents\drowsiness-detection[1]\drowsiness-detection\buzz.mp3"


face_cascade = cv2.CascadeClassifier(r"c:\Users\luvpi\OneDrive\Documents\drowsiness-detection[1]\drowsiness-detection\haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(r"c:\Users\luvpi\OneDrive\Documents\drowsiness-detection[1]\drowsiness-detection\haarcascade_eye_tree_eyeglasses.xml")


cap = cv2.VideoCapture(0)
a = 0
b = 0
c = time.time()

def play_alert():
    pygame.mixer.music.load(alert_sound)
    pygame.mixer.music.play()

while True:
    ret, img = cap.read()
    if not ret:
        print("Failed to capture image")
        break
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) == 0:
        print("No face detected")
    
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

        roi_gray = gray[y:y + h, x:x + w]
        roi_color = img[y:y + h, x:x + w]
        
        eyes = eye_cascade.detectMultiScale(roi_gray)
        
        if (time.time() - c) >= 15:
            if a / (a + b + 1e-5) >= 0.2:  # Avoid division by zero
                play_alert()
                print("**** ALERT *****", a, b, a / (a + b + 1e-5))
            else:
                print("Safe", a / (a + b + 1e-5))
            c = time.time()
            a = 0
            b = 0
        
        if len(eyes) == 0:
            a += 1
            print('No eyes detected!')
        else:
            b += 1
            print('Eyes detected!')
            
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
    
    cv2.imshow('Sleep Detection', img)
    
    k = cv2.waitKey(1) & 0xFF
    if k == 27:  # Press 'ESC' to exit
        print("No eyes detected count:", a)
        print("Total frames detected:", (a + b))
        break

cap.release()
cv2.destroyAllWindows()
