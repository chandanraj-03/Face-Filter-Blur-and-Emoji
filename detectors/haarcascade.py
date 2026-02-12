import cv2
from .base import BaseDetector


class HaarcascadeDetector(BaseDetector):

    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self._available = not self.face_cascade.empty()

        if not self._available:
            print("Warning: Failed to load Haarcascade classifier")

    @property
    def name(self) -> str:
        return "haarcascade"

    def detect_faces(self, frame, gray=None):
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return faces

    def is_available(self) -> bool:
        return self._available
