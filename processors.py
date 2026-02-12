import cv2
import os
import time
from face_blurrer import FaceBlurrer
from emoji import FaceFilter


def blur_webcam(blur_type='gaussian', blur_amount=51, detector_type='haarcascade', mode='blur'):
    use_emoji_mode = (mode == 'emoji')

    if use_emoji_mode:
        EMOJI_FOLDER = "emojis"
        print("\n" + "="*50)
        print("FACE FILTER - BLUR & EMOJI MODE")
        print("="*50)
        print(f"\nLooking for emojis in: {os.path.abspath(EMOJI_FOLDER)}")
        face_filter = FaceFilter(EMOJI_FOLDER, detector_type)
    else:
        print("Starting webcam...")
        print("  Press 'q' to quit")
        print("  Press 'b' to change blur type")
        print("  Press 'd' to switch detector (DNN/Haarcascade)")
        print("  Press 'c' to capture screenshot")
        print("  Press 'r' to start/stop recording")
        blurrer = FaceBlurrer(blur_type, blur_amount, detector_type)

    cap = cv2.VideoCapture(0)
    if use_emoji_mode:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: Cannot access webcam")
        return

    if use_emoji_mode:
        print("\n" + "-"*50)
        print("CONTROLS:")
        print("  Q / ESC  : Quit")
        print("  M        : Toggle mode (Blur / Emoji)")
        print("  B        : Switch to Blur mode")
        print("  E        : Switch to Emoji mode")
        print("  D        : Switch detector (Haarcascade/DNN)")
        print("  LEFT/RIGHT Arrow : Cycle through emojis")
        print("  SPACE    : Random emoji")
        print("  + / =    : Increase blur strength")
        print("  - / _    : Decrease blur strength")
        print("  R        : Reload emoji images")
        print("  C        : Capture screenshot")
        print("  V        : Start/Stop recording")
        print("-"*50 + "\n")
        WIN_NAME = "Face Filter"
    else:
        WIN_NAME = "Webcam Face Blur"

    if use_emoji_mode:
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

    os.makedirs('captures', exist_ok=True)

    blur_types = ['gaussian', 'median', 'pixelate']
    current_blur_idx = blur_types.index(blur_type) if not use_emoji_mode else 0

    is_recording = False
    video_writer = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read frame")
            break

        if use_emoji_mode:
            frame = cv2.flip(frame, 1)
            result, face_count = face_filter.process_frame(frame)
        else:
            result, face_count = blurrer.detect_and_blur(frame)

        if is_recording and video_writer is not None:
            video_writer.write(result)

        if use_emoji_mode:
            detector_name = face_filter.detector_type.upper()
            if face_filter.mode == FaceFilter.MODE_BLUR:
                line1 = f"Mode: BLUR | Blur: {face_filter.blur_strength}"
            else:
                emoji_name = face_filter.emoji_images[face_filter.current_emoji_index]['name'] if face_filter.emoji_images else "None"
                emoji_display = os.path.splitext(emoji_name)[0].capitalize()
                line1 = f"Mode: EMOJI | Current: {emoji_display}"
            line2 = f"Faces: {face_count} | Detector: {detector_name}"

            cv2.putText(result, line1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(result, line1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            cv2.putText(result, line2, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(result, line2, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            cv2.putText(result, f"Faces: {face_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(result, f"Blur: {blurrer.blur_type}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(result, f"Detector: {blurrer.detector_type.upper()}", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if is_recording:
            cv2.putText(result, "[REC]", (result.shape[1] - 100, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.circle(result, (result.shape[1] - 110, 25), 8, (0, 0, 255), -1)

        if use_emoji_mode:
            controls_text = "Q:Quit | M:Mode | D:Detector | Arrows:Emoji | C:Capture | V:Record"
            cv2.putText(result, controls_text, (10, result.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
            cv2.putText(result, controls_text, (10, result.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        else:
            cv2.putText(result, "q:quit  b:blur  d:detector  c:capture  r:record", (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow(WIN_NAME, result)

        key = cv2.waitKeyEx(1) if use_emoji_mode else (cv2.waitKey(1) & 0xFF)

        if use_emoji_mode:
            if key == ord('q') or key == ord('Q') or key == 27:
                break
            elif key == ord('m') or key == ord('M'):
                face_filter.toggle_mode()
            elif key == ord('b') or key == ord('B'):
                face_filter.set_mode(FaceFilter.MODE_BLUR)
            elif key == ord('e') or key == ord('E'):
                face_filter.set_mode(FaceFilter.MODE_EMOJI)
            elif key == ord('d') or key == ord('D'):
                face_filter.switch_detector()
            elif key == 2424832 or key == 81:
                face_filter.prev_emoji()
            elif key == 2555904 or key == 83:
                face_filter.next_emoji()
            elif key == ord(' '):
                face_filter.random_emoji()
            elif key == ord('+') or key == ord('='):
                face_filter.blur_strength = min(151, face_filter.blur_strength + 10)
                if face_filter.blur_strength % 2 == 0:
                    face_filter.blur_strength += 1
                print(f"Blur strength: {face_filter.blur_strength}")
            elif key == ord('-') or key == ord('_'):
                face_filter.blur_strength = max(11, face_filter.blur_strength - 10)
                if face_filter.blur_strength % 2 == 0:
                    face_filter.blur_strength += 1
                print(f"Blur strength: {face_filter.blur_strength}")
            elif key == ord('r') or key == ord('R'):
                print("Reloading emoji images...")
                face_filter.emoji_images = []
                face_filter._load_emoji_images()
            elif key == ord('c') or key == ord('C'):
                timestamp = time.strftime('%Y%m%d_%H%M%S')
                filename = f'captures/capture_{timestamp}.png'
                cv2.imwrite(filename, result)
                print(f"Screenshot saved: {filename}")
            elif key == ord('v') or key == ord('V'):
                if not is_recording:
                    timestamp = time.strftime('%Y%m%d_%H%M%S')
                    filename = f'captures/recording_{timestamp}.mp4'
                    h, w = result.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
                    video_writer = cv2.VideoWriter(filename, fourcc, fps, (w, h))
                    is_recording = True
                    print(f"Recording started: {filename}")
                else:
                    is_recording = False
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None
                    print("Recording stopped")
        else:
            if key == ord('q'):
                break
            elif key == ord('b'):
                current_blur_idx = (current_blur_idx + 1) % len(blur_types)
                blurrer.blur_type = blur_types[current_blur_idx]
                print(f"Switched to {blurrer.blur_type} blur")
            elif key == ord('d'):
                blurrer.switch_detector()
            elif key == ord('c') or key == ord('C'):
                timestamp = time.strftime('%Y%m%d_%H%M%S')
                filename = f'captures/capture_{timestamp}.png'
                cv2.imwrite(filename, result)
                print(f"Screenshot saved: {filename}")
            elif key == ord('r') or key == ord('R'):
                if not is_recording:
                    timestamp = time.strftime('%Y%m%d_%H%M%S')
                    filename = f'captures/recording_{timestamp}.mp4'
                    h, w = result.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
                    video_writer = cv2.VideoWriter(filename, fourcc, fps, (w, h))
                    is_recording = True
                    print(f"Recording started: {filename}")
                else:
                    is_recording = False
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None
                    print("Recording stopped")

    if is_recording and video_writer is not None:
        video_writer.release()
        print("Recording saved")

    cap.release()
    cv2.destroyAllWindows()
    if use_emoji_mode:
        print("\nFace Filter closed.")
    else:
        print("Webcam closed")


def blur_image(input_path, output_path='blurred_image.jpg',
               blur_type='gaussian', blur_amount=51, detector_type='haarcascade'):
    print(f"Processing image: {input_path}")
    print(f"Using {detector_type.upper()} detector")

    img = cv2.imread(input_path)
    if img is None:
        print(f"Error: Cannot read image from {input_path}")
        return

    blurrer = FaceBlurrer(blur_type, blur_amount, detector_type)
    blurred_img, face_count = blurrer.detect_and_blur(img)

    cv2.imwrite(output_path, blurred_img)
    print(f"Found {face_count} face(s)")
    print(f"Saved blurred image to {output_path}")

    cv2.imshow('Original', img)
    cv2.imshow('Blurred', blurred_img)
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def blur_video(input_path, output_path='blurred_video.mp4',
               blur_type='gaussian', blur_amount=51, detector_type='haarcascade'):
    print(f"Processing video: {input_path}")
    print(f"Using {detector_type.upper()} detector")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {input_path}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    blurrer = FaceBlurrer(blur_type, blur_amount, detector_type)
    frame_count = 0

    print(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
    print("Processing... Press 'q' to stop early")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        blurred_frame, face_count = blurrer.detect_and_blur(frame)
        out.write(blurred_frame)

        frame_count += 1

        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {frame_count}/{total_frames} ({progress:.1f}%)")

        cv2.imshow('Processing Video (Press q to skip)', blurred_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Stopping early...")
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames")
    print(f"Saved blurred video to {output_path}")
