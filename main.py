import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
import pygame
import time

# -------------------- Initialize Pygame for Alarm --------------------
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")  # Make sure this file exists in the same folder

# -------------------- Load Dlib Models --------------------
face_detector = dlib.get_frontal_face_detector()
landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# -------------------- Aspect Ratio Functions --------------------
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[3], mouth[9])   # 51, 59
    B = dist.euclidean(mouth[2], mouth[10])  # 50, 58
    C = dist.euclidean(mouth[4], mouth[8])   # 52, 56
    D = dist.euclidean(mouth[0], mouth[6])   # 48, 54
    return (A + B + C) / (3.0 * D)

# -------------------- Landmark Indexes --------------------
LEFT_EYE = list(range(42, 48))
RIGHT_EYE = list(range(36, 42))
MOUTH = list(range(48, 60))

# -------------------- Thresholds and Constants --------------------
EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_TIME = 2
MISSING_FACE_TIME = 2
MOUTH_AR_THRESH = 0.75
YAWN_CONSEC_FRAMES = 15

# -------------------- Initialize Flags --------------------
cap = cv2.VideoCapture(1)  # Use your working camera index
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

alarm_on = False
start_time = None
missing_face_time = None 
yawn_counter = 0

# -------------------- Main Loop --------------------
while True:
    ret, frame = cap.read()
    if not ret:
        continue  # skip if frame not captured

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector(gray)

    status = "Awake"
    current_time = time.time()

    if len(faces) == 0:
        if missing_face_time is None:
            missing_face_time = current_time
        elif current_time - missing_face_time >= MISSING_FACE_TIME:
            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.play()
                alarm_on = True
            status = "Driver Not Detected"
    else:
        missing_face_time = None
        for face in faces:
            x, y, w, h = face.left(), face.top(), face.width(), face.height()
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Person", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            landmarks = landmark_predictor(gray, face)

            left_eye = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in LEFT_EYE])
            right_eye = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in RIGHT_EYE])
            mouth = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in MOUTH])

            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0

            mar = mouth_aspect_ratio(mouth)

            # Optional drawing
            cv2.polylines(frame, [mouth], True, (255, 0, 0), 1)

            # -------------------- Yawn Detection --------------------
            if mar > MOUTH_AR_THRESH:
                yawn_counter += 1
                if yawn_counter >= YAWN_CONSEC_FRAMES:
                    if not pygame.mixer.music.get_busy():
                        pygame.mixer.music.play()
                    status = "Yawning"
            else:
                yawn_counter = 0

            # -------------------- Eye-based Drowsiness Detection --------------------
            if ear < EYE_AR_THRESH:
                if start_time is None:
                    start_time = current_time
                elif current_time - start_time >= EYE_AR_CONSEC_TIME:
                    if not pygame.mixer.music.get_busy():
                        pygame.mixer.music.play()
                        alarm_on = True
                    status = "Drowsing"
            else:
                start_time = None
                if alarm_on:
                    pygame.mixer.music.stop()
                    alarm_on = False

    cv2.putText(frame, f"Status: {status}", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("Drowsy Driver Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------- Cleanup --------------------
cap.release()
cv2.destroyAllWindows()
