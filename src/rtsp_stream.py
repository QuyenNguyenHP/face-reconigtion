import cv2
from config.config import RTSP_URL, FRAME_WIDTH, FRAME_HEIGHT


def open_rtsp_stream():
    cap = cv2.VideoCapture(RTSP_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError("Cannot open RTSP stream")

    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
