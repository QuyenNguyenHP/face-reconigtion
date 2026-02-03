# Face Recognition RTSP

Real-time face detection and recognition from an RTSP stream using OpenCV and face_recognition.

## Features
- Connects to an RTSP stream and reads frames
- Detects faces with OpenCV Haar cascades
- Matches faces against known images

## Requirements
- Python 3.9+ recommended
- Dependencies in `requirements.txt`

## Setup
1) Create a virtual environment:

```bash
python -m venv .venv
```

2) Activate the virtual environment (Linux):

```bash
source .venv/bin/activate
```

3) Install dependencies:

```bash
pip install -r requirements.txt
```

4) Create a `.env` file in the project root (or edit the existing one):

```env
RTSP_URL=rtsp://<user>:<pass>@<host>:<port>/<path>
FACE_CASCADE_PATH=models/haarcascade_frontalface_default.xml
KNOWN_FACES_DIR=known_faces
```

Download the OpenCV Haar cascade model `haarcascade_frontalface_default.xml` and place it at `models/`.

5) Add known faces:
- Put images into `known_faces/`
- File name (without extension) becomes the label, e.g. `alice.jpg` -> `alice`

## Run
```bash
python -m src.main
```

Press `q` to quit.

## Project Structure
- `src/main.py` - Entry point: capture loop, inference, drawing, and UI
- `src/rtsp_stream.py` - RTSP connection and frame reading
- `src/face_detector.py` - Face detection setup and drawing
- `src/face_recognizer.py` - Face recognition logic
- `config/config.py` - Environment config and defaults
- `models/` - Model file location
- `known_faces/` - Labeled face images

## Flowwork (Execution Flow)
```mermaid
flowchart TD
    A[Start] --> B[Load .env and config]
    B --> C[Open RTSP stream]
    C --> D[Init FaceDetector]
    D --> E[Init FaceRecognizer]
    E --> F{Read frame}
    F -->|None| F
    F -->|Frame| G[Detect faces]
    G --> H{Faces found?}
    H -->|No| M[Show frame]
    H -->|Yes| I[Encode faces]
    I --> J[Match against known faces]
    J --> K[Draw boxes + labels]
    K --> M
    M --> N{Press q?}
    N -->|No| F
    N -->|Yes| O[Release camera and close windows]
    O --> P[End]
```

## Notes
- If the stream cannot be opened, the app raises an error in `open_rtsp_stream()`.
- If the cascade path is missing, `FaceDetector` raises a clear error with guidance.
- If no known faces are found, all detections are labeled `Unknown`.
