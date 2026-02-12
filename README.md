# Face Filter — Blur & Emoji

A Python application for real-time face detection, privacy blurring, and fun emoji overlays using your webcam. Built with OpenCV and PySide6.

## 🌟 Features

- **Real-time Face Detection**:
  - **Haarcascade**: Fast and efficient (default).
  - **DNN (Deep Neural Network)**: High accuracy for better detection.

- **Privacy & Fun Modes**:
  - **Blur Mode**: Adjustable blur strength for privacy.
  - **Emoji Mode**: Automatically overlays emojis on detected faces.

- **Media Support**:
  - Live Webcam feed.

- **Modern UI**:
  - User-friendly Dark Mode interface built with **PySide6**.
  - Sidebar controls for all settings.
  - Real-time FPS and Face Count display.

- **Capture & Record**:
  - Take instant screenshots.
  - Record processed video (standard MP4).

## 🛠️ Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/chandanraj-03/Face-Filter-Blur-and-Emoji.git
    cd Face-Filter-Blur-and-Emoji
    ```

2.  **Install dependencies**:
    Ensure you have Python 3.x installed. Then run:
    ```bash
    pip install opencv-python numpy PySide6
    ```
    *(Note: `opencv-contrib-python` might be needed for some specific modules, but `opencv-python` usually suffices).*

3.  **Download DNN Models (Optional)**:
    For DNN detection to work, ensure you have the required model files in `detectors/` (e.g., `res10_300x300_ssd_iter_140000.caffemodel` and `deploy.prototxt`).

## 🚀 Usage

Run the application:
```bash
python app.py
```
This launches the PySide6 application where you can control everything via the sidebar.

## 🎮 Controls

- Use the **Sidebar** to toggle Webcam, switch Modes (Blur/Emoji), select Detectors, and adjust Sliders.
- **Emoji Grid**: Click an emoji to select it.
- **Capture/Record**: Use the buttons in the "Actions" group.

## 📂 Project Structure

```
blur_face/
├── captures/           # Saved screenshots and recordings
├── detectors/          # Face detection modules and models
├── emojis/             # Folder for emoji images
├── app.py              # Main application entry point & GUI
├── emoji.py            # Emoji processing logic
├── face_blurrer.py     # Face blurring logic
└── processors.py       # Core processing functions
```
