import cv2
import numpy as np
import os
from .base import BaseDetector


class DNNDetector(BaseDetector):

    def __init__(self, confidence_threshold=0.5):
        self.dnn_net = None
        self.confidence_threshold = confidence_threshold
        self._available = False
        self._load_model()

    def _load_model(self):
        try:
            model_dir = os.path.dirname(os.path.abspath(__file__))

            prototxt_path = os.path.join(model_dir, 'deploy.prototxt')
            caffemodel_path = os.path.join(model_dir, 'res10_300x300_ssd_iter_140000.caffemodel')

            if os.path.exists(prototxt_path) and os.path.exists(caffemodel_path):
                self.dnn_net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)
                self._available = True
                print("DNN model loaded successfully")
            else:
                print(f"DNN model files not found. Please download:")
                print(f"  1. deploy.prototxt")
                print(f"  2. res10_300x300_ssd_iter_140000.caffemodel")
                print(f"  Place them in: {model_dir}")
        except Exception as e:
            print(f"Error loading DNN model: {e}")

    @property
    def name(self) -> str:
        return "dnn"

    def detect_faces(self, frame, gray=None):
        if self.dnn_net is None:
            return []

        h, w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0), swapRB=False, crop=False
        )

        self.dnn_net.setInput(blob)
        detections = self.dnn_net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                faces.append((x1, y1, x2 - x1, y2 - y1))

        return faces

    def is_available(self) -> bool:
        return self._available
