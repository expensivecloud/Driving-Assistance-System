# Driving Assistance System

A real-time driver assistance system that uses computer vision for road scene understanding and driver fatigue detection.

Built with Python, YOLOv8, MediaPipe, and OpenCV.

## About

This project combines two things:

1. **Road scene perception** - Detects and segments vehicles, pedestrians, traffic signs using YOLOv8 in real time.
2. **Driver fatigue monitoring** - Tracks the driver's eyes using MediaPipe face mesh and calculates EAR (Eye Aspect Ratio) to detect drowsiness.

Both run in parallel using threads so the system stays responsive.

## Features

- Object detection and instance segmentation using YOLOv8n-seg (cars, trucks, buses, pedestrians, stop signs)
- Color-coded segmentation overlays with bounding boxes
- Proximity warning when a vehicle gets too close (>40% of frame height)
- Drowsiness detection using EAR algorithm with 6 facial landmarks per eye
- Audio alert (plays sound when drowsiness is detected for sustained period)
- Adaptive webcam support - works with 0, 1, or 2 cameras
- CLI argument to select view mode when using single camera

## How it works

### Road View
- Frames go through YOLOv8n-seg for instance segmentation
- Objects like cars, trucks, buses, persons, stop signs get highlighted with colored masks and bounding boxes
- If a vehicle's bounding box is more than 40% of the frame height, it shows a "VEHICLE TOO CLOSE" warning

### Driver View
- MediaPipe Face Mesh extracts 478 facial landmarks
- 6 landmarks per eye are used to calculate EAR:

```
EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
```

- If EAR stays below 0.22 for 50+ consecutive frames, a drowsiness alert sound plays
- Alert stops when the driver opens their eyes

### Camera Modes

The system auto-detects how many webcams are connected:

| Cameras | What happens |
|---------|-------------|
| 0 | Shows error message and exits |
| 1 | Runs selected mode (road/driver/both from single feed) |
| 2+ | Dual camera mode - cam 0 for road, cam 1 for driver |

## Tech Stack

- **YOLOv8** (Ultralytics) - Object detection and segmentation
- **MediaPipe** - Face mesh / landmark detection
- **OpenCV** - Video capture and display
- **scipy** - EAR distance calculations
- **Pygame** - Audio alerts
- **Python threading** - Parallel processing

## Project Structure

```
Driving_Assistance_System/
├── main_app.py          # Main application
├── main2.py             # Alternate TensorFlow-based version
├── assets/
│   ├── yolov8n-seg.pt   # YOLOv8 model weights
│   ├── alert_sound.mp3  # Alert audio
│   └── yolov8n-seg.onnx # ONNX export
├── f/                   # Experimental scripts
├── .gitignore
└── README.md
```

## Setup

### Requirements
- Python 3.11+
- Webcam

### Installation

```bash
git clone https://github.com/expensivecloud/Driving-Assistance-System.git
cd Driving-Assistance-System

python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

pip install opencv-python numpy ultralytics mediapipe scipy pygame
```

### Usage

```bash
# Run with default settings (both views)
python main_app.py

# Run only road detection (useful with 1 webcam)
python main_app.py --mode road

# Run only drowsiness detection
python main_app.py --mode driver
```

Press `q` to quit.

## Configuration

These can be tweaked in `main_app.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--mode` | `both` | CLI arg - `road`, `driver`, or `both` |
| `EAR_THRESHOLD` | `0.22` | EAR below this = eyes closed |
| `CONSECUTIVE_FRAMES` | `50` | Frames before triggering alert |

## References

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Google MediaPipe](https://github.com/google/mediapipe)
- EAR algorithm from Soukupova and Cech (2016) - "Real-Time Eye Blink Detection using Facial Landmarks"
