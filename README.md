# 🚗 Driving Assistance System

A real-time AI-powered driver assistance system that combines **road scene understanding** with **driver fatigue detection** to enhance driving safety.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?logo=yolo)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Mesh-green?logo=google)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red?logo=opencv)

---

## 📌 Overview

This system provides a unified driver assistance framework that fuses two critical perception pipelines:

1. **Road Scene Perception** — Real-time detection and segmentation of vehicles, pedestrians, traffic signs, and road obstacles using YOLOv8.
2. **Driver Fatigue Monitoring** — Continuous driver alertness estimation using Eye Aspect Ratio (EAR) analysis with MediaPipe facial landmark detection.

Both pipelines run concurrently using a multi-threaded architecture for optimal performance, with **adaptive camera support** — automatically detecting available webcams and adjusting behavior accordingly.

---

## ✨ Features

- **Real-Time Object Detection & Segmentation** — YOLOv8n-seg model detects and segments cars, trucks, buses, pedestrians, and stop signs with color-coded overlays.
- **Proximity Warning** — Alerts when a detected vehicle occupies more than 40% of the frame height, indicating dangerous proximity.
- **Drowsiness Detection** — EAR-based algorithm using 6 facial landmarks per eye to continuously monitor driver alertness.
- **Audio Alerts** — Pygame-powered alert sound triggers when drowsiness is detected for a sustained period (50+ consecutive frames).
- **Multi-Threaded Pipeline** — Separate threads for road view processing and driver monitoring ensure smooth, non-blocking real-time performance.
- **Adaptive Camera Support** — Automatically detects 0, 1, or 2 webcams and adjusts behavior:
  - **No webcam**: Displays error message and exits gracefully.
  - **1 webcam**: Runs in selectable mode (`--mode road`, `--mode driver`, or both views from single camera).
  - **2 webcams**: Full dual-camera mode with dedicated feeds for road and driver views.
- **Dual-View Display** — Simultaneous display of annotated road view and driver monitoring view with EAR values.

---

## 🏗️ Architecture

```
┌──────────────┐
│   Webcam     │
│  (Single)    │
└──────┬───────┘
       │ Frame
       ├──────────────────────┐
       ▼                      ▼
┌──────────────┐     ┌───────────────────┐
│  Road View   │     │  Driver View      │
│  Thread      │     │  Thread           │
│              │     │                   │
│ YOLOv8n-seg  │     │ MediaPipe Face    │
│ ► Vehicles   │     │ Mesh (478 pts)    │
│ ► Pedestrians│     │ ► EAR Calculation │
│ ► Signs      │     │ ► Drowsiness      │
│ ► Proximity  │     │   Detection       │
└──────┬───────┘     └────────┬──────────┘
       │                      │
       ▼                      ▼
┌──────────────┐     ┌───────────────────┐
│ Road View    │     │ Driver View       │
│ Window       │     │ Window + Alerts   │
└──────────────┘     └───────────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Object Detection & Segmentation | [YOLOv8n-seg](https://docs.ultralytics.com/) (Ultralytics) |
| Face Landmark Detection | [MediaPipe Face Mesh](https://google.github.io/mediapipe/) (478 landmarks) |
| Drowsiness Algorithm | Eye Aspect Ratio (EAR) with scipy |
| Computer Vision | OpenCV |
| Audio Alerts | Pygame |
| Concurrency | Python threading + Queue |

---

## 📁 Project Structure

```
Driving_Assistance_System/
├── main_app.py                 # Main application — unified driver assistance system
├── main2.py                    # Alternate implementation (TensorFlow-based)
├── assets/
│   ├── yolov8n-seg.pt          # YOLOv8 nano segmentation model weights
│   ├── alert_sound.mp3         # Drowsiness alert audio file
│   └── yolov8n-seg.onnx        # ONNX export of YOLOv8 model
├── f/                          # Additional experimental scripts
│   ├── bt1.py
│   ├── bt2.py
│   ├── bt3.py
│   ├── importcv2.py
│   └── mc.py
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- Webcam (built-in or USB)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/expensivecloud/Driving-Assistance-System.git
   cd Driving-Assistance-System
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install opencv-python numpy ultralytics mediapipe scipy pygame
   ```

### Running the Application

The system automatically detects available webcams and adapts:

```bash
# Default: runs both views (auto-detects cameras)
python main_app.py

# With 1 webcam — choose a specific view:
python main_app.py --mode road      # Road scene detection only
python main_app.py --mode driver    # Drowsiness detection only
python main_app.py --mode both      # Both views from single camera (default)
```

| Webcams Detected | Behavior |
|------------------|----------|
| **0** | Prints `"No webcam detected"` and exits |
| **1** | Runs selected `--mode` (defaults to both views from single feed) |
| **2+** | Full dual-camera mode (camera 0 → road, camera 1 → driver) |

- Press **`q`** to quit.

---

## ⚙️ Configuration

Key parameters in `main_app.py` that can be tuned:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--mode` | `both` | CLI arg: `road`, `driver`, or `both` (used when 1 webcam) |
| `EAR_THRESHOLD` | `0.22` | EAR value below which eyes are considered closed |
| `CONSECUTIVE_FRAMES` | `50` | Number of consecutive low-EAR frames before triggering alert |

---

## 🔬 How It Works

### Road Scene Perception
- Each frame is passed through **YOLOv8n-seg** for instance segmentation.
- Detected objects of interest (`car`, `truck`, `bus`, `person`, `stop sign`) are highlighted with:
  - Color-coded segmentation masks (semi-transparent overlays)
  - Bounding boxes with class labels
- **Proximity detection**: If a non-person object's bounding box exceeds 40% of the frame height, a "VEHICLE TOO CLOSE" warning is displayed.

### Driver Fatigue Detection
- **MediaPipe Face Mesh** extracts 478 facial landmarks in real time.
- Six landmarks per eye (indices for left: `[362, 385, 387, 263, 373, 380]`, right: `[33, 160, 158, 133, 153, 144]`) are used to compute the **Eye Aspect Ratio (EAR)**:

$$EAR = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$

- When EAR drops below the threshold for a sustained number of frames, an audible drowsiness alert is triggered.
- The alert stops automatically when the driver's eyes reopen.

---

## 📄 License

This project is open-source and available for educational and research purposes.

---

## 🙏 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for object detection and segmentation
- [Google MediaPipe](https://github.com/google/mediapipe) for face landmark detection
- [OpenCV](https://opencv.org/) for computer vision utilities
- EAR algorithm based on Soukupová and Čech (2016), *"Real-Time Eye Blink Detection using Facial Landmarks"*
