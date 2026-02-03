from pathlib import Path

import cv2

from config.config import (
    FACE_CASCADE_PATH,
    DETECTION_SCALE_FACTOR,
    DETECTION_MIN_NEIGHBORS,
)


class FaceDetector:
    def __init__(self):
        if not FACE_CASCADE_PATH:
            raise RuntimeError(
                "FACE_CASCADE_PATH is not set. Set it in .env or config."
            )
        if not Path(FACE_CASCADE_PATH).is_file():
            raise FileNotFoundError(
                f"Face cascade not found at {FACE_CASCADE_PATH}. "
                "Download haarcascade_frontalface_default.xml and place it "
                "there, or set FACE_CASCADE_PATH to the correct path."
            )

        self.detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)
        if self.detector.empty():
            raise RuntimeError(
                "Failed to load face cascade model. "
                "Check that the XML file is valid."
            )

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=DETECTION_SCALE_FACTOR,
            minNeighbors=DETECTION_MIN_NEIGHBORS,
        )
        return faces

    @staticmethod
    def draw(frame, faces, labels=None):
        for idx, (x, y, w, h) in enumerate(faces):
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            if labels:
                label = labels[idx]
                cv2.putText(
                    frame,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
