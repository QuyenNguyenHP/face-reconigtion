from pathlib import Path

import numpy as np

from config.config import KNOWN_FACES_DIR, RECOGNITION_TOLERANCE

try:
    import face_recognition
except ImportError as exc:
    raise RuntimeError(
        "face_recognition is not installed. "
        "Install dependencies from requirements.txt."
    ) from exc


class FaceRecognizer:
    def __init__(self):
        self.known_names = []
        self.known_encodings = []
        self._load_known_faces()

    def _load_known_faces(self):
        faces_dir = Path(KNOWN_FACES_DIR)
        if not faces_dir.exists():
            faces_dir.mkdir(parents=True, exist_ok=True)
            return

        for image_path in faces_dir.iterdir():
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            name = image_path.stem
            image = face_recognition.load_image_file(str(image_path))
            encodings = face_recognition.face_encodings(image)
            if not encodings:
                continue

            self.known_names.append(name)
            self.known_encodings.append(encodings[0])

    def recognize(self, frame, faces):
        if not faces:
            return []
        if not self.known_encodings:
            return ["Unknown" for _ in faces]

        rgb = frame[:, :, ::-1]
        locations = [self._to_location(face) for face in faces]
        encodings = face_recognition.face_encodings(rgb, locations)

        labels = []
        for encoding in encodings:
            distances = face_recognition.face_distance(
                self.known_encodings, encoding
            )
            if len(distances) == 0:
                labels.append("Unknown")
                continue

            best_idx = int(np.argmin(distances))
            if distances[best_idx] <= RECOGNITION_TOLERANCE:
                labels.append(self.known_names[best_idx])
            else:
                labels.append("Unknown")

        while len(labels) < len(faces):
            labels.append("Unknown")

        return labels

    @staticmethod
    def _to_location(face):
        x, y, w, h = face
        top = y
        right = x + w
        bottom = y + h
        left = x
        return (top, right, bottom, left)
