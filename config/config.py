import os
from dotenv import load_dotenv

load_dotenv()

RTSP_URL = os.getenv("RTSP_URL")
FACE_CASCADE_PATH = os.getenv(
    "FACE_CASCADE_PATH",
    os.path.join("models", "haarcascade_frontalface_default.xml"),
)
KNOWN_FACES_DIR = os.getenv("KNOWN_FACES_DIR", "known_faces")

FRAME_WIDTH = 960
FRAME_HEIGHT = 540

DETECTION_SCALE_FACTOR = 1.1
DETECTION_MIN_NEIGHBORS = 5
RECOGNITION_TOLERANCE = 0.5
