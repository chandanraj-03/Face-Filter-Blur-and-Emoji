import cv2
import numpy as np
from detectors import HaarcascadeDetector, DNNDetector


class FaceBlurrer:
    def __init__(self, blur_type='gaussian', blur_amount=51, detector_type='haarcascade'):
        self.blur_type = blur_type
        self.blur_amount = blur_amount if blur_amount % 2 == 1 else blur_amount + 1
        self.detector_type = detector_type

        self.haarcascade_detector = HaarcascadeDetector()
        self.dnn_detector = DNNDetector()

        if self.detector_type == 'dnn' and not self.dnn_detector.is_available():
            print("Using Haarcascade as fallback.")
            self.detector_type = 'haarcascade'

    @property
    def current_detector(self):
        if self.detector_type == 'dnn':
            return self.dnn_detector
        return self.haarcascade_detector

    def switch_detector(self):
        if self.detector_type == 'haarcascade':
            if self.dnn_detector.is_available():
                self.detector_type = 'dnn'
                print("Switched to DNN detector")
            else:
                print("DNN model not available. Staying with Haarcascade.")
        else:
            self.detector_type = 'haarcascade'
            print("Switched to Haarcascade detector")

    def detect_and_blur(self, frame):
        faces = self.current_detector.detect_faces(frame)

        for (x, y, w, h) in faces:
            if w <= 0 or h <= 0:
                continue

            face_region = frame[y:y+h, x:x+w].copy()

            if self.blur_type == 'gaussian':
                blurred = cv2.GaussianBlur(face_region,
                                          (self.blur_amount, self.blur_amount), 30)
            elif self.blur_type == 'median':
                blurred = cv2.medianBlur(face_region, self.blur_amount)
            elif self.blur_type == 'pixelate':
                temp = cv2.resize(face_region, (self.blur_amount, self.blur_amount),
                                interpolation=cv2.INTER_LINEAR)
                blurred = cv2.resize(temp, (w, h),
                                   interpolation=cv2.INTER_NEAREST)

            mask = np.zeros((h, w), dtype=np.uint8)
            center = (w // 2, h // 2)
            axes = (w // 2, h // 2)
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

            mask_3ch = cv2.merge([mask, mask, mask])
            result = np.where(mask_3ch == 255, blurred, face_region)

            frame[y:y+h, x:x+w] = result

        return frame, len(faces)
