import sys
import os
import time
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QComboBox, QGroupBox,
    QGridLayout, QScrollArea, QStatusBar, QSizePolicy,
    QFrame, QSpacerItem, QMessageBox
)
from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtGui import QImage, QPixmap, QIcon, QFont, QAction

from emoji import FaceFilter



DARK_STYLE = """
QMainWindow {
    background-color: #0d1117;
}
QWidget {
    color: #e6edf3;
    font-family: 'Segoe UI', 'Inter', sans-serif;
    font-size: 13px;
}


#sidebar {
    background-color: #161b22;
    border-left: 1px solid #21262d;
}


QGroupBox {
    background-color: #1c2128;
    border: 1px solid #30363d;
    border-radius: 10px;
    margin-top: 14px;
    padding: 14px 10px 10px 10px;
    font-weight: bold;
    font-size: 12px;
    color: #8b949e;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 2px 14px;
    color: #8b949e;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
}


QPushButton {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 600;
    color: #e6edf3;
    min-height: 18px;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #484f58;
}
QPushButton:pressed {
    background-color: #1c2128;
}
QPushButton:checked {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: white;
}
QPushButton#captureBtn {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: white;
}
QPushButton#captureBtn:hover {
    background-color: #388bfd;
}
QPushButton#recordBtn {
    background-color: #21262d;
    border-color: #30363d;
}
QPushButton#recordBtn:checked {
    background-color: #da3633;
    border-color: #f85149;
    color: white;
}
QPushButton#recordBtn:hover {
    background-color: #30363d;
}


QPushButton#modeBlur, QPushButton#modeEmoji {
    font-size: 13px;
    padding: 10px;
    border-radius: 8px;
}
QPushButton#modeBlur:checked, QPushButton#modeEmoji:checked {
    background-color: #1f6feb;
    border-color: #388bfd;
}


QSlider::groove:horizontal {
    background: #21262d;
    height: 6px;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #1f6feb;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}
QSlider::sub-page:horizontal {
    background: #1f6feb;
    border-radius: 3px;
}


QComboBox {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 6px 12px;
    min-height: 20px;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #1c2128;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
    color: #e6edf3;
}


QScrollArea {
    border: none;
    background-color: transparent;
}
QScrollBar:vertical {
    background: #161b22;
    width: 8px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #30363d;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #484f58;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}


QStatusBar {
    background-color: #161b22;
    border-top: 1px solid #21262d;
    color: #8b949e;
    font-size: 12px;
}


#videoPanel {
    background-color: #0d1117;
    border: 1px solid #21262d;
    border-radius: 12px;
}
#videoLabel {
    background-color: #0d1117;
    border-radius: 12px;
}


QPushButton.emojiBtn {
    padding: 4px;
    border-radius: 6px;
    min-width: 50px;
    min-height: 50px;
    max-width: 60px;
    max-height: 60px;
}
QPushButton.emojiBtn:checked {
    border: 2px solid #1f6feb;
    background-color: #1c2128;
}


QProgressBar {
    background-color: #21262d;
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk {
    background-color: #1f6feb;
    border-radius: 4px;
}


QLabel#titleLabel {
    font-size: 18px;
    font-weight: bold;
    color: #e6edf3;
    padding: 4px 0;
}
QLabel#subtitleLabel {
    font-size: 11px;
    color: #8b949e;
}
QLabel.valueLabel {
    color: #58a6ff;
    font-weight: bold;
    font-size: 13px;
}
"""
class FaceBlurApp(QMainWindow):


    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Filter — Blur & Emoji")
        self.setMinimumSize(1060, 680)
        self.resize(1200, 750)


        self.cap = None
        self.face_filter = None
        self.is_recording = False
        self.video_writer = None
        self.current_frame = None
        self.processed_frame = None
        self.fps_counter = 0
        self.fps_time = time.time()
        self.fps_display = 0

        self._webcam_active = False


        self._build_menubar()
        self._build_central()
        self._build_statusbar()

        
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._process_frame)


    def _build_menubar(self):
        menubar = self.menuBar()
        menubar.setStyleSheet("""
            QMenuBar { background-color: #161b22; color: #e6edf3; border-bottom: 1px solid #21262d; padding: 2px; }
            QMenuBar::item:selected { background-color: #30363d; border-radius: 4px; }
            QMenu { background-color: #1c2128; border: 1px solid #30363d; border-radius: 6px; padding: 4px; }
            QMenu::item { padding: 6px 24px; border-radius: 4px; }
            QMenu::item:selected { background-color: #1f6feb; }
        """)

        file_menu = menubar.addMenu("File")

        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)


    def _build_central(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(12, 8, 8, 8)
        layout.setSpacing(8)


        video_container = QWidget()
        video_container.setObjectName("videoPanel")
        video_lay = QVBoxLayout(video_container)
        video_lay.setContentsMargins(8, 8, 8, 8)

        self.video_label = QLabel()
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setMinimumSize(480, 360)
        self._show_placeholder()
        video_lay.addWidget(self.video_label)




        layout.addWidget(video_container, stretch=1)


        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFixedWidth(330)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar_scroll.setObjectName("sidebar")

        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar_lay = QVBoxLayout(sidebar)
        sidebar_lay.setContentsMargins(16, 8, 12, 12)
        sidebar_lay.setSpacing(8)


        title_row = QHBoxLayout()
        title = QLabel("Face Filter")
        title.setObjectName("titleLabel")
        title_row.addWidget(title)
        title_row.addStretch()

        help_btn = QPushButton("i")
        help_btn.setObjectName("helpBtn")
        help_btn.setFixedSize(28, 28)
        help_btn.setCursor(Qt.PointingHandCursor)
        help_btn.setToolTip("About this project")
        help_btn.setStyleSheet("""
            QPushButton#helpBtn {
                background-color: #21262d;
                color: white;
                border: 1px solid #30363d;
                border-radius: 14px;
                font-size: 14px;
                font-weight: bold;
                font-color: white;
            }
            QPushButton#helpBtn:hover {
                background-color: #30363d;
                border-color: white;
            }
        """)
        help_btn.clicked.connect(self._show_help)
        title_row.addWidget(help_btn)
        sidebar_lay.addLayout(title_row)

        subtitle = QLabel("Blur  ·  Emoji  ·  Detect")
        subtitle.setObjectName("subtitleLabel")
        sidebar_lay.addWidget(subtitle)


        self.webcam_btn = QPushButton("▶  Start Webcam")
        self.webcam_btn.setCheckable(True)
        self.webcam_btn.setStyleSheet("""
            QPushButton { font-size: 14px; padding: 12px; border-radius: 10px;
                          background-color: #238636; border-color: #2ea043; color: white; font-weight: bold; }
            QPushButton:hover { background-color: #2ea043; }
            QPushButton:checked { background-color: #da3633; border-color: #f85149; }
            QPushButton:checked:hover { background-color: #f85149; }
        """)
        self.webcam_btn.clicked.connect(self._toggle_webcam)
        sidebar_lay.addWidget(self.webcam_btn)


        mode_group = QGroupBox("MODE")
        mode_lay = QHBoxLayout(mode_group)
        self.btn_blur = QPushButton("🔲  Blur")
        self.btn_blur.setObjectName("modeBlur")
        self.btn_blur.setCheckable(True)
        self.btn_blur.setChecked(True)
        self.btn_blur.clicked.connect(lambda: self._set_mode("blur"))

        self.btn_emoji = QPushButton("😀  Emoji")
        self.btn_emoji.setObjectName("modeEmoji")
        self.btn_emoji.setCheckable(True)
        self.btn_emoji.clicked.connect(lambda: self._set_mode("emoji"))

        mode_lay.addWidget(self.btn_blur)
        mode_lay.addWidget(self.btn_emoji)
        sidebar_lay.addWidget(mode_group)


        det_group = QGroupBox("DETECTOR")
        det_lay = QVBoxLayout(det_group)
        self.detector_combo = QComboBox()
        self.detector_combo.addItems(["Haarcascade (Fast)", "DNN (Accurate)"])
        self.detector_combo.currentIndexChanged.connect(self._change_detector)
        det_lay.addWidget(self.detector_combo)
        sidebar_lay.addWidget(det_group)


        blur_group = QGroupBox("BLUR STRENGTH")
        blur_lay = QVBoxLayout(blur_group)

        self.blur_value_label = QLabel("51")
        self.blur_value_label.setProperty("class", "valueLabel")
        self.blur_value_label.setAlignment(Qt.AlignCenter)
        blur_lay.addWidget(self.blur_value_label)

        self.blur_slider = QSlider(Qt.Horizontal)
        self.blur_slider.setRange(11, 151)
        self.blur_slider.setSingleStep(10)
        self.blur_slider.setValue(51)
        self.blur_slider.valueChanged.connect(self._blur_changed)
        blur_lay.addWidget(self.blur_slider)
        sidebar_lay.addWidget(blur_group)


        emoji_group = QGroupBox("EMOJI")
        emoji_lay = QVBoxLayout(emoji_group)

        self.emoji_grid = QGridLayout()
        self.emoji_grid.setSpacing(4)
        emoji_lay.addLayout(self.emoji_grid)


        nav_lay = QHBoxLayout()
        prev_btn = QPushButton("◀ Prev")
        prev_btn.clicked.connect(self._prev_emoji)
        rand_btn = QPushButton("🎲 Random")
        rand_btn.clicked.connect(self._random_emoji)
        next_btn = QPushButton("Next ▶")
        next_btn.clicked.connect(self._next_emoji)
        nav_lay.addWidget(prev_btn)
        nav_lay.addWidget(rand_btn)
        nav_lay.addWidget(next_btn)
        emoji_lay.addLayout(nav_lay)

        self.emoji_name_label = QLabel("—")
        self.emoji_name_label.setAlignment(Qt.AlignCenter)
        self.emoji_name_label.setStyleSheet("color: #58a6ff; font-weight: bold;")
        emoji_lay.addWidget(self.emoji_name_label)

        opacity_label = QLabel("Opacity")
        opacity_label.setStyleSheet("color: #8b949e; font-size: 11px; margin-top: 4px;")
        emoji_lay.addWidget(opacity_label)

        opacity_row = QHBoxLayout()
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.valueChanged.connect(self._opacity_changed)
        opacity_row.addWidget(self.opacity_slider)

        self.opacity_value_label = QLabel("100%")
        self.opacity_value_label.setProperty("class", "valueLabel")
        self.opacity_value_label.setFixedWidth(45)
        self.opacity_value_label.setAlignment(Qt.AlignCenter)
        opacity_row.addWidget(self.opacity_value_label)
        emoji_lay.addLayout(opacity_row)

        sidebar_lay.addWidget(emoji_group)


        action_group = QGroupBox("ACTIONS")
        action_lay = QVBoxLayout(action_group)

        self.capture_btn = QPushButton("📷  Capture Screenshot")
        self.capture_btn.setObjectName("captureBtn")
        self.capture_btn.clicked.connect(self._capture_screenshot)
        action_lay.addWidget(self.capture_btn)

        self.record_btn = QPushButton("⏺  Start Recording")
        self.record_btn.setObjectName("recordBtn")
        self.record_btn.setCheckable(True)
        self.record_btn.clicked.connect(self._toggle_recording)
        action_lay.addWidget(self.record_btn)

        sidebar_lay.addWidget(action_group)





        sidebar_lay.addSpacerItem(
            QSpacerItem(0, 0, QSizePolicy.Minimum, QSizePolicy.Expanding)
        )

        footer = QLabel("<p style='text-align: center; margin-top: 16px; color: #a0a0b0;'><i>Made with ❤️ by Chandan Raj</i></p>")
        footer.setAlignment(Qt.AlignCenter)
        footer.setTextFormat(Qt.RichText)
        sidebar_lay.addWidget(footer)

        sidebar_scroll.setWidget(sidebar)
        layout.addWidget(sidebar_scroll)


        self._init_face_filter()
        self._populate_emoji_grid()


    def _build_statusbar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        self.status_fps = QLabel("FPS: —")
        self.status_faces = QLabel("Faces: —")
        self.status_mode = QLabel("Mode: Blur")
        self.status_recording = QLabel("")

        for lbl in [self.status_fps, self.status_faces, self.status_mode, self.status_recording]:
            self.status_bar.addPermanentWidget(lbl)


    def _init_face_filter(self):

        self.face_filter = FaceFilter("emojis", "haarcascade")

    def _show_placeholder(self):
        self.video_label.setText(
            "<div style='text-align:center; padding: 40px;'>"
            "<p style='font-size:48px;'>📷</p>"
            "<p style='font-size:16px; color:#8b949e;'>Click <b>Start Webcam</b> to begin</p>"
            "<p style='font-size:12px; color:#484f58;'>Or open an image / video file</p>"
            "</div>"
        )

    def _populate_emoji_grid(self):

        while self.emoji_grid.count():
            item = self.emoji_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.emoji_buttons = []

        if not self.face_filter or not self.face_filter.emoji_images:
            lbl = QLabel("No emojis found in emojis/ folder")
            lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
            lbl.setWordWrap(True)
            self.emoji_grid.addWidget(lbl, 0, 0)
            return

        cols = 4
        for i, emoji_data in enumerate(self.face_filter.emoji_images):
            btn = QPushButton()
            btn.setProperty("class", "emojiBtn")
            btn.setCheckable(True)
            btn.setToolTip(os.path.splitext(emoji_data['name'])[0].capitalize())


            img = emoji_data['image']
            thumb = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
            if thumb.shape[2] == 4:
                qimg = QImage(thumb.data, 48, 48, thumb.strides[0], QImage.Format_RGBA8888)

                thumb_rgba = cv2.cvtColor(thumb, cv2.COLOR_BGRA2RGBA)
                qimg = QImage(thumb_rgba.data, 48, 48, thumb_rgba.strides[0], QImage.Format_RGBA8888)
            else:
                thumb_rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
                qimg = QImage(thumb_rgb.data, 48, 48, thumb_rgb.strides[0], QImage.Format_RGB888)

            btn.setIcon(QIcon(QPixmap.fromImage(qimg)))
            btn.setIconSize(QSize(44, 44))

            if i == self.face_filter.current_emoji_index:
                btn.setChecked(True)

            btn.clicked.connect(lambda checked, idx=i: self._select_emoji(idx))
            self.emoji_grid.addWidget(btn, i // cols, i % cols)
            self.emoji_buttons.append(btn)

        self._update_emoji_label()


    def _toggle_webcam(self, checked):
        if checked:
            self._start_webcam()
        else:
            self._stop_webcam()

    def _start_webcam(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            self.webcam_btn.setChecked(False)
            QMessageBox.warning(self, "Webcam Error", "Could not open webcam.")
            return

        self._webcam_active = True
        self.webcam_btn.setText("⏹  Stop Webcam")
        self.fps_time = time.time()
        self.fps_counter = 0
        self.timer.start(33)

    def _stop_webcam(self):
        self.timer.stop()
        self._webcam_active = False


        if self.is_recording:
            self._toggle_recording()

        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = None

        self.webcam_btn.setText("▶  Start Webcam")
        self._show_placeholder()
        self.status_fps.setText("FPS: —")
        self.status_faces.setText("Faces: —")


    def _process_frame(self):
        if not self.cap or not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)
        self.current_frame = frame
        result, num_faces = self.face_filter.process_frame(frame)


        if self.is_recording and self.video_writer is not None:
            self.video_writer.write(result)

        self.processed_frame = result


        self.fps_counter += 1
        elapsed = time.time() - self.fps_time
        if elapsed >= 1.0:
            self.fps_display = int(self.fps_counter / elapsed)
            self.fps_counter = 0
            self.fps_time = time.time()


        self.status_fps.setText(f"FPS: {self.fps_display}")
        self.status_faces.setText(f"Faces: {num_faces}")
        mode_text = "Blur" if self.face_filter.mode == FaceFilter.MODE_BLUR else "Emoji"
        self.status_mode.setText(f"Mode: {mode_text}")


        display = result.copy()
        if self.is_recording:
            cv2.circle(display, (display.shape[1] - 30, 25), 10, (0, 0, 255), -1)
            cv2.putText(display, "REC", (display.shape[1] - 80, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        self._display_frame(display)

    def _display_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)


        scaled = pixmap.scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled)



    def _set_mode(self, mode):
        if mode == "blur":
            self.face_filter.set_mode(FaceFilter.MODE_BLUR)
            self.btn_blur.setChecked(True)
            self.btn_emoji.setChecked(False)
        else:
            self.face_filter.set_mode(FaceFilter.MODE_EMOJI)
            self.btn_blur.setChecked(False)
            self.btn_emoji.setChecked(True)

        mode_text = "Blur" if mode == "blur" else "Emoji"
        self.status_mode.setText(f"Mode: {mode_text}")



    def _change_detector(self, index):
        if not self.face_filter:
            return
        if index == 0:
            self.face_filter.detector_type = 'haarcascade'
        else:
            if self.face_filter.dnn_detector.is_available():
                self.face_filter.detector_type = 'dnn'
            else:
                QMessageBox.warning(self, "DNN Unavailable",
                                    "DNN model files not found. Using Haarcascade.")
                self.detector_combo.setCurrentIndex(0)



    def _blur_changed(self, value):

        if value % 2 == 0:
            value += 1
        self.blur_value_label.setText(str(value))
        if self.face_filter:
            self.face_filter.blur_strength = value

    def _opacity_changed(self, value):
        self.opacity_value_label.setText(f"{value}%")
        if self.face_filter:
            self.face_filter.emoji_opacity = value / 100.0



    def _select_emoji(self, idx):
        if not self.face_filter or not self.face_filter.emoji_images:
            return
        self.face_filter.current_emoji_index = idx

        for i, btn in enumerate(self.emoji_buttons):
            btn.setChecked(i == idx)
        self._update_emoji_label()

    def _prev_emoji(self):
        if self.face_filter:
            self.face_filter.prev_emoji()
            self._sync_emoji_selection()

    def _next_emoji(self):
        if self.face_filter:
            self.face_filter.next_emoji()
            self._sync_emoji_selection()

    def _random_emoji(self):
        if self.face_filter:
            self.face_filter.random_emoji()
            self._sync_emoji_selection()

    def _sync_emoji_selection(self):
        idx = self.face_filter.current_emoji_index
        for i, btn in enumerate(self.emoji_buttons):
            btn.setChecked(i == idx)
        self._update_emoji_label()

    def _update_emoji_label(self):
        if self.face_filter and self.face_filter.emoji_images:
            name = self.face_filter.emoji_images[self.face_filter.current_emoji_index]['name']
            display_name = os.path.splitext(name)[0].capitalize()
            self.emoji_name_label.setText(display_name)
        else:
            self.emoji_name_label.setText("—")



    def _capture_screenshot(self):
        if self.processed_frame is None:
            QMessageBox.information(self, "No Frame", "No frame to capture. Start webcam first.")
            return
        os.makedirs('captures', exist_ok=True)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        filename = f'captures/capture_{timestamp}.png'
        cv2.imwrite(filename, self.processed_frame)
        self.status_bar.showMessage(f"Screenshot saved: {filename}", 3000)



    def _toggle_recording(self):
        if not self._webcam_active:
            self.record_btn.setChecked(False)
            QMessageBox.information(self, "No Webcam", "Start webcam before recording.")
            return

        if not self.is_recording:
            os.makedirs('captures', exist_ok=True)
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            filename = f'captures/recording_{timestamp}.mp4'
            if self.processed_frame is not None:
                h, w = self.processed_frame.shape[:2]
            else:
                h, w = 480, 640
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = int(self.cap.get(cv2.CAP_PROP_FPS)) if self.cap else 30
            fps = fps if fps > 0 else 30
            self.video_writer = cv2.VideoWriter(filename, fourcc, fps, (w, h))
            self.is_recording = True
            self.record_btn.setText("⏹  Stop Recording")
            self.status_recording.setText("🔴 REC")
            self.status_recording.setStyleSheet("color: #f85149; font-weight: bold;")
            self.status_bar.showMessage(f"Recording: {filename}", 3000)
        else:
            self.is_recording = False
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            self.record_btn.setText("⏺  Start Recording")
            self.record_btn.setChecked(False)
            self.status_recording.setText("")
            self.status_bar.showMessage("Recording saved", 3000)







    def _show_help(self):
        dialog = QMessageBox(self)
        dialog.setWindowTitle("About Face Filter")
        dialog.setTextFormat(Qt.RichText)
        dialog.setText(
            "<h2 style='color:#58a6ff; margin-bottom:4px;'>Face Filter</h2>"
            "<p style='color:#8b949e; font-size:12px;'>Blur · Emoji · Detect</p>"
        )
        dialog.setInformativeText(
            "<p style='font-size:13px;'>"
            "<b>Face Filter</b> is a real-time face detection application powered by "
            "<b>OpenCV</b> and <b>PySide6</b>. It detects faces using Haarcascade or DNN "
            "models and lets you blur them or overlay fun emoji masks."
            "</p>"
            "<hr style='border-color:#30363d;'>"
            "<p style='font-size:12px;'><b>✨ Features</b></p>"
            "<ul style='font-size:12px; margin-left:-10px;'>"
            "<li>🔲 <b>Face Blur</b> — Gaussian blur with adjustable strength</li>"
            "<li>😀 <b>Emoji Overlay</b> — Replace faces with emoji masks</li>"
            "<li>📷 <b>Screenshot</b> — Capture processed frames</li>"
            "<li>⏺ <b>Video Recording</b> — Record webcam sessions</li>"
            "<li>🔍 <b>Dual Detectors</b> — Haarcascade (fast) or DNN (accurate)</li>"
            "</ul>"
            "<hr style='border-color:#30363d;'>"
            "<p style='font-size:11px; color:#8b949e;'>"
            "Built with ❤️ by <b>Chandan Raj</b>"
            "</p>"
        )
        dialog.setStyleSheet("""
            QMessageBox {
                background-color: #161b22;
            }
            QMessageBox QLabel {
                color: #e6edf3;
                min-width: 380px;
            }
            QPushButton {
                background-color: #21262d;
                color: #e6edf3;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 6px 20px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #30363d;
            }
        """)
        dialog.exec()
    def closeEvent(self, event):
        self.timer.stop()

        if self.is_recording and self.video_writer:
            self.video_writer.release()

        if self.cap and self.cap.isOpened():
            self.cap.release()

        event.accept()
def launch_ui():
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLE)
    window = FaceBlurApp()
    window.show()
    sys.exit(app.exec())
if __name__ == "__main__":
    launch_ui()
