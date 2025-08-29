import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist
import simpleaudio as sa

# ----------------------
# Configuration
# ----------------------
EAR_THRESHOLD = 0.25      # Eye aspect ratio threshold
CONSEC_FRAMES = 20        # Consecutive frames to trigger beep
BEEP_SOUND = "beep.wav"   # Place a beep .wav file in the same folder
counter = 0               # Frame counter

# ----------------------
# Initialize Mediapipe Face Mesh
# ----------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

# Eye landmark indices (from Mediapipe Face Mesh)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]   # Example for left eye EAR
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380] # Example for right eye EAR

# ----------------------
# Helper function
# ----------------------
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def play_beep():
    wave_obj = sa.WaveObject.from_wave_file(BEEP_SOUND)
    wave_obj.play()

# ----------------------
# Start webcam
# ----------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape

            # Extract eye coordinates
            left_eye = np.array([[int(face_landmarks.landmark[i].x * w),
                                  int(face_landmarks.landmark[i].y * h)] for i in LEFT_EYE_IDX])
            right_eye = np.array([[int(face_landmarks.landmark[i].x * w),
                                   int(face_landmarks.landmark[i].y * h)] for i in RIGHT_EYE_IDX])

            leftEAR = eye_aspect_ratio(left_eye)
            rightEAR = eye_aspect_ratio(right_eye)
            ear = (leftEAR + rightEAR) / 2.0

            # Draw eyes
            cv2.polylines(frame, [left_eye], True, (0, 255, 0), 1)
            cv2.polylines(frame, [right_eye], True, (0, 255, 0), 1)

            # Check drowsiness
            if ear < EAR_THRESHOLD:
                counter += 1
                if counter >= CONSEC_FRAMES:
                    play_beep()
                    counter = 0
            else:
                counter = 0

            # Display EAR
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Drowsiness Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
