import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pygame

# Load alert sound
pygame.mixer.init()
pygame.mixer.music.load("assets/alert_sound.mp3")

# Load YOLO model (choose TF SavedModel or TFLite)
yolo_model = tf.saved_model.load("assets/yolov8n-seg_saved_model")  # if SavedModel
# OR
# interpreter = tf.lite.Interpreter(model_path="assets/yolov8n-seg.tflite")
# interpreter.allocate_tensors()

# Mediapipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# Helper to play alert
def play_alert():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.play()

# Open webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run face mesh
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Example: Eye drowsiness detection (EAR calculation etc.)
            # TODO: Add your drowsiness calculation here

            # Trigger alert
            play_alert()

    # Run YOLO inference
    input_tensor = tf.convert_to_tensor(frame[None, ...], dtype=tf.uint8)
    detections = yolo_model(input_tensor)  # TF YOLO call

    # Draw bounding boxes
    for det in detections["detection_boxes"].numpy():
        ymin, xmin, ymax, xmax = det
        (h, w, _) = frame.shape
        cv2.rectangle(frame,
                      (int(xmin * w), int(ymin * h)),
                      (int(xmax * w), int(ymax * h)),
                      (0, 255, 0), 2)

    cv2.imshow("Driver Assistance", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
