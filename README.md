# Automatic Video Privacy Protection

## 1. Project Overview

This project is a Python-based video privacy protection application that automatically detects people and blurs their face, head, and neck regions while preserving the remaining areas of the video as much as possible.

The application combines pre-trained deep learning models with traditional computer vision techniques and provides a user-friendly interface built with **Streamlit**.

It belongs to the CSX4208 Deep Learning Course.  

## 2. Features

- Video upload supporting MP4, AVI, MOV, and MKV.
- Multiple-person detection using YOLO11n.
- Face detection using YuNet.
- Automatic head-to-neck privacy region estimation.
- Adaptive Gaussian blurring.
- Fallback mechanism for undetected faces.
- Full-video frame-by-frame processing.
- Two processing modes.
- Video preview and download.
- Processing progress and performance statistics.

## 3. Technologies

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLO11n | Person detection |
| YuNet | Face detection |
| OpenCV | Image and video processing |
| PyTorch | Deep learning inference |
| NumPy | Image array operations |
| Streamlit | Web-based user interface |
| FFmpeg | H.264 video encoding |

## 4. System Workflow

1. Upload a video.
2. Extract video frames sequentially.
3. Detect people using YOLO11n.
4. Detect faces within each person region using YuNet.
5. Expand the detected face region to cover the head and neck.
6. Apply an upper-person-region fallback when face detection fails.
7. Apply adaptive Gaussian blur.
8. Write the processed frames into an output video.
9. Convert the output video to H.264 format.
10. Preview and download the processed video.

## 5. Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Ensure that the following pretrained model files are available:

```text
models/yolo11n.pt
models/yunet.onnx
```

## 6. How to Run the Application

Execute the following command from the project directory:

```bash
python -m streamlit run app.py
```

Open the application in a web browser:

```text
http://localhost:8501
```

## 7. Processing Modes

| Mode | Inference Size | Confidence Threshold |
|---|---:|---:|
| Fast Mode | 640 | 0.40 |
| High Coverage Mode | 1280 | 0.25 |

Fast Mode is suitable for standard scenes, while High Coverage Mode is designed to improve detection coverage in crowded and distant-person scenarios.

## 8. Limitations

- Person and face detection may fail under challenging visual conditions.
- Bounding box expansion may blur some non-sensitive regions.
- The fallback mechanism may include parts of the shoulders.
- Frame-by-frame detection may produce temporal inconsistencies.
- Original audio is not preserved.
- Processing speed depends on video resolution, scene complexity, and hardware performance.

The processed video should be reviewed before sharing because automatic blurring does not guarantee complete anonymization.

## Acknowledgements

This project uses pre-trained YOLO11n models from Ultralytics and the YuNet face detection model from OpenCV Zoo.