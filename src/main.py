import cv2

from src.rtsp_stream import open_rtsp_stream, read_frame
from src.face_detector import FaceDetector
from src.face_recognizer import FaceRecognizer


def main():
    cap = open_rtsp_stream()
    detector = FaceDetector()
    recognizer = FaceRecognizer()

    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                continue

            faces = detector.detect(frame)
            labels = recognizer.recognize(frame, faces)
            detector.draw(frame, faces, labels)

            cv2.imshow("Face Recognition RTSP", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
