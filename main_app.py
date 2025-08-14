import cv2
import numpy as np
import pygame
import mediapipe as mp
from scipy.spatial import distance as dist
from ultralytics import YOLO
import os
import threading
from queue import Queue

# --- Configuration and File Paths ---
YOLO_MODEL_PATH = os.path.join("assets", "yolov8n-seg.pt")
SOUND_FILE = os.path.join("assets", "alert_sound.mp3")
# Use a single camera index since you have one webcam
CAMERA_INDEX = 0 

# --- File Existence Checks ---
if not os.path.exists(YOLO_MODEL_PATH):
    print(f"Error: YOLOv8 model file not found at '{YOLO_MODEL_PATH}'")
    exit()
if not os.path.exists(SOUND_FILE):
    print(f"Error: Sound file not found at '{SOUND_FILE}'")
    exit()

# --- Initialize Modules ---
pygame.mixer.init()
pygame.mixer.music.load(SOUND_FILE)
object_model = YOLO(YOLO_MODEL_PATH)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# --- Drowsiness Detection Logic ---
def calculate_ear(eye_landmarks):
    v1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    v2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    h = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    return (v1 + v2) / (2.0 * h) if h != 0 else 0.25

EAR_THRESHOLD = 0.22
CONSECUTIVE_FRAMES = 50
FRAME_COUNTER = 0
IS_ALERT_ON = False
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

# --- Threading Setup ---
stop_event = threading.Event()
road_cam_queue = Queue(maxsize=1)
driver_cam_queue = Queue(maxsize=1)
road_results_queue = Queue(maxsize=1)
driver_results_queue = Queue(maxsize=1)

# --- Worker Function for Road View (Object Detection) ---
def process_road_view():
    while not stop_event.is_set():
        ret, road_frame = road_cam_queue.get()
        if not ret:
            break

        frame_height, frame_width, _ = road_frame.shape
        results = object_model(road_frame, verbose=False)

        for r in results:
            if r.masks is not None:
                for i, mask in enumerate(r.masks.data):
                    box = r.boxes[i]
                    cls = int(box.cls[0])
                    label = object_model.names[cls]

                    if label in ["car", "truck", "bus", "person", "stop sign"]:
                        overlay = road_frame.copy()
                        mask_img = mask.cpu().numpy().astype("uint8")
                        mask_img = cv2.resize(mask_img, (frame_width, frame_height))
                        contours, _ = cv2.findContours(mask_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                        color = (0, 255, 0)
                        if label == "person": color = (0, 0, 255)
                        if label in ["car", "truck", "bus"]: color = (255, 165, 0)

                        cv2.drawContours(overlay, contours, -1, color, -1)
                        alpha = 0.4
                        road_frame = cv2.addWeighted(overlay, alpha, road_frame, 1 - alpha, 0)

                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(road_frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(road_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        
                        if label != "person" and (y2 - y1) > frame_height * 0.4:
                            cv2.putText(road_frame, "VEHICLE TOO CLOSE", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        
        if not road_results_queue.full():
            road_results_queue.put(road_frame)

# --- Worker Function for Driver View (Drowsiness Detection) ---
def process_driver_view():
    global FRAME_COUNTER, IS_ALERT_ON
    while not stop_event.is_set():
        ret, driver_frame = driver_cam_queue.get()
        if not ret:
            break

        driver_frame = cv2.flip(driver_frame, 1)
        rgb_frame = cv2.cvtColor(driver_frame, cv2.COLOR_BGR2RGB)
        face_results = face_mesh.process(rgb_frame)

        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                h, w, _ = driver_frame.shape
                coords = np.array([(lm.x * w, lm.y * h) for lm in face_landmarks.landmark], dtype=np.int32)
                ear = (calculate_ear(coords[LEFT_EYE_INDICES]) + calculate_ear(coords[RIGHT_EYE_INDICES])) / 2.0

                if ear < EAR_THRESHOLD:
                    FRAME_COUNTER += 1
                    if FRAME_COUNTER >= CONSECUTIVE_FRAMES:
                        cv2.putText(driver_frame, "DROWSINESS ALERT!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        if not IS_ALERT_ON:
                            pygame.mixer.music.play(-1)
                            IS_ALERT_ON = True
                else:
                    FRAME_COUNTER = 0
                    if IS_ALERT_ON:
                        pygame.mixer.music.stop()
                        IS_ALERT_ON = False
                cv2.putText(driver_frame, f"EAR: {ear:.2f}", (w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        if not driver_results_queue.full():
            driver_results_queue.put(driver_frame)

# --- Initialize a single Video Capture for the webcam ---
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print(f"Error: Could not open camera at index {CAMERA_INDEX}.")
    exit()

# --- Start Worker Threads ---
road_thread = threading.Thread(target=process_road_view, daemon=True)
driver_thread = threading.Thread(target=process_driver_view, daemon=True)
road_thread.start()
driver_thread.start()

print("Starting Driving Assistance System... Press 'q' to quit.")

# --- Main Application Loop (UI Thread) ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame from camera. Exiting.")
        break

    # Create copies of the frame for each processing thread
    road_frame_copy = frame.copy()
    driver_frame_copy = frame.copy()

    # Put raw frames into queues for processing
    if not road_cam_queue.full():
        road_cam_queue.put((ret, road_frame_copy))
    if not driver_cam_queue.full():
        driver_cam_queue.put((ret, driver_frame_copy))

    # Get processed frames from queues
    try:
        road_frame_processed = road_results_queue.get_nowait()
        cv2.imshow("Road View - Object Segmentation", road_frame_processed)
    except Exception:
        cv2.imshow("Road View - Object Segmentation", road_frame_copy)

    try:
        driver_frame_processed = driver_results_queue.get_nowait()
        cv2.imshow("Driver View - Drowsiness Detection", driver_frame_processed)
    except Exception:
        cv2.imshow("Driver View - Drowsiness Detection", cv2.flip(driver_frame_copy, 1))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
print("Shutting down...")
stop_event.set()
road_thread.join()
driver_thread.join()
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
