import cv2
import numpy as np
import os
import glob
import time
import random
from face_blurrer import FaceBlurrer


class FaceFilter(FaceBlurrer):

    MODE_BLUR = "blur"
    MODE_EMOJI = "emoji"

    def __init__(self, emoji_folder="emojis", detector_type='haarcascade'):
        super().__init__(blur_type='gaussian', blur_amount=51, detector_type=detector_type)

        self.emoji_folder = emoji_folder
        self.emoji_images = []
        self.current_emoji_index = 0
        self.mode = self.MODE_BLUR
        self.emoji_opacity = 1.0

        self.blur_strength = self.blur_amount

        self.auto_reload = True
        self.reload_interval = 2.0
        self._last_reload_check = time.time()
        self._folder_state = {}

        self._load_emoji_images()
        self._update_folder_state()

    def _update_folder_state(self):
        self._folder_state = {}
        if not os.path.exists(self.emoji_folder):
            return

        patterns = ["*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp", "*.webp"]
        for pattern in patterns:
            for filepath in glob.glob(os.path.join(self.emoji_folder, pattern)):
                try:
                    self._folder_state[filepath] = os.path.getmtime(filepath)
                except:
                    pass
            for filepath in glob.glob(os.path.join(self.emoji_folder, pattern.upper())):
                try:
                    self._folder_state[filepath] = os.path.getmtime(filepath)
                except:
                    pass

    def _check_folder_changes(self):
        if not self.auto_reload:
            return False

        current_time = time.time()
        if current_time - self._last_reload_check < self.reload_interval:
            return False

        self._last_reload_check = current_time

        current_state = {}
        if os.path.exists(self.emoji_folder):
            patterns = ["*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp", "*.webp"]
            for pattern in patterns:
                for filepath in glob.glob(os.path.join(self.emoji_folder, pattern)):
                    try:
                        current_state[filepath] = os.path.getmtime(filepath)
                    except:
                        pass
                for filepath in glob.glob(os.path.join(self.emoji_folder, pattern.upper())):
                    try:
                        current_state[filepath] = os.path.getmtime(filepath)
                    except:
                        pass

        if current_state != self._folder_state:
            print("\n[Auto-Reload] Emoji folder changed, reloading images...")
            self.emoji_images = []
            self._load_emoji_images()
            self._folder_state = current_state
            return True

        return False

    def _load_emoji_images(self):
        if not os.path.exists(self.emoji_folder):
            print(f"Warning: Emoji folder '{self.emoji_folder}' not found.")
            print(f"Creating folder at: {os.path.abspath(self.emoji_folder)}")
            os.makedirs(self.emoji_folder, exist_ok=True)
            return

        patterns = ["*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp", "*.webp"]
        emoji_files = []

        for pattern in patterns:
            emoji_files.extend(glob.glob(os.path.join(self.emoji_folder, pattern)))
            emoji_files.extend(glob.glob(os.path.join(self.emoji_folder, pattern.upper())))

        emoji_files = sorted(list(set(emoji_files)))

        if not emoji_files:
            print(f"Warning: No emoji images found in '{self.emoji_folder}'")
            print("Supported formats: PNG, JPG, JPEG, GIF, BMP, WEBP")
            return

        for emoji_path in emoji_files:
            try:
                img = cv2.imread(emoji_path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    print(f"Could not load: {emoji_path}")
                    continue

                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
                elif img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

                self.emoji_images.append({
                    'image': img,
                    'name': os.path.basename(emoji_path)
                })

                print(f"Loaded emoji: {os.path.basename(emoji_path)}")

            except Exception as e:
                print(f"Error loading {emoji_path}: {e}")

        print(f"\nLoaded {len(self.emoji_images)} emoji(s)")

        if self.current_emoji_index >= len(self.emoji_images):
            self.current_emoji_index = 0

    def detect_faces(self, frame):
        return self.current_detector.detect_faces(frame)

    def apply_blur(self, frame, faces):
        result = frame.copy()

        for (x, y, w, h) in faces:
            x = max(0, x)
            y = max(0, y)
            x2 = min(frame.shape[1], x + w)
            y2 = min(frame.shape[0], y + h)

            if x2 <= x or y2 <= y:
                continue

            region = result[y:y2, x:x2]

            blurred = cv2.GaussianBlur(region, (self.blur_strength, self.blur_strength), 0)

            mask = np.zeros((y2-y, x2-x), dtype=np.uint8)
            center = ((x2-x) // 2, (y2-y) // 2)
            axes = ((x2-x) // 2, (y2-y) // 2)
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

            mask_3ch = cv2.merge([mask, mask, mask])
            blended = np.where(mask_3ch == 255, blurred, region)

            result[y:y2, x:x2] = blended

        return result

    def overlay_emoji(self, frame, x, y, w, h, emoji_img):
        padding_w = int(w * 0.4)
        padding_h = int(h * 0.5)

        new_x = max(0, x - padding_w)
        new_y = max(0, y - padding_h)
        new_w = min(frame.shape[1] - new_x, w + 2 * padding_w)
        new_h = min(frame.shape[0] - new_y, h + 2 * padding_h)

        x, y, w, h = new_x, new_y, new_w, new_h

        if w <= 0 or h <= 0:
            return frame

        resized_emoji = cv2.resize(emoji_img, (w, h), interpolation=cv2.INTER_AREA)

        if resized_emoji.shape[2] == 4:
            alpha = (resized_emoji[:, :, 3] / 255.0) * self.emoji_opacity
            emoji_bgr = resized_emoji[:, :, :3]
        else:
            alpha = np.ones((h, w), dtype=np.float32)
            emoji_bgr = resized_emoji

        roi = frame[y:y+h, x:x+w]

        for c in range(3):
            roi[:, :, c] = (alpha * emoji_bgr[:, :, c] +
                          (1 - alpha) * roi[:, :, c]).astype(np.uint8)

        frame[y:y+h, x:x+w] = roi

        return frame

    def apply_emoji(self, frame, faces):
        result = frame.copy()

        if not self.emoji_images:
            return result

        emoji_img = self.emoji_images[self.current_emoji_index]['image']

        for (x, y, w, h) in faces:
            result = self.overlay_emoji(result, x, y, w, h, emoji_img)

        return result

    def next_emoji(self):
        if self.emoji_images:
            self.current_emoji_index = (self.current_emoji_index + 1) % len(self.emoji_images)
            print(f"Emoji: {self.emoji_images[self.current_emoji_index]['name']}")

    def prev_emoji(self):
        if self.emoji_images:
            self.current_emoji_index = (self.current_emoji_index - 1) % len(self.emoji_images)
            print(f"Emoji: {self.emoji_images[self.current_emoji_index]['name']}")

    def random_emoji(self):
        if len(self.emoji_images) > 1:
            new_index = random.randint(0, len(self.emoji_images) - 1)
            while new_index == self.current_emoji_index:
                new_index = random.randint(0, len(self.emoji_images) - 1)
            self.current_emoji_index = new_index
            print(f"Emoji: {self.emoji_images[self.current_emoji_index]['name']}")

    def toggle_mode(self):
        if self.mode == self.MODE_BLUR:
            self.mode = self.MODE_EMOJI
        else:
            self.mode = self.MODE_BLUR
        print(f"Mode: {self.mode.upper()}")

    def set_mode(self, mode):
        if mode in [self.MODE_BLUR, self.MODE_EMOJI]:
            self.mode = mode
            print(f"Mode: {self.mode.upper()}")

    def process_frame(self, frame):
        self._check_folder_changes()

        faces = self.detect_faces(frame)

        if self.mode == self.MODE_BLUR:
            result = self.apply_blur(frame, faces)
        else:
            result = self.apply_emoji(frame, faces)

        return result, len(faces)
