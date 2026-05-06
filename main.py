# main.py
# Entry point sistem deteksi pejalan kaki & warna baju.

import cv2
import time
from fish_detector import FishDetector
from visualizer import FishVisualizer
from logger import init_log, write_log
from config import (
    CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT,
    WINDOW_NAME_MAIN, LOG_ENABLED, LOG_INTERVAL_FRAMES,
)


def main():
    print("=" * 60)
    print("  SISTEM DETEKSI PEJALAN KAKI & WARNA BAJU")
    print("=" * 60)

    if LOG_ENABLED:
        init_log()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Kamera] Resolusi aktif: {actual_w}x{actual_h}")

    detector   = FishDetector(frame_w=actual_w, frame_h=actual_h)
    visualizer = FishVisualizer()

    prev_time   = time.time()
    fps         = 0.0
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Main] Gagal membaca frame. Keluar.")
            break

        frame = cv2.flip(frame, 1)

        # Deteksi
        detections = detector.detect(frame)

        # Visualisasi
        frame = visualizer.draw_detections(frame, detections)
        frame = visualizer.draw_hud(frame, detections, fps)

        cv2.imshow(WINDOW_NAME_MAIN, frame)

        # Logging berkala
        frame_count += 1
        if LOG_ENABLED and frame_count % LOG_INTERVAL_FRAMES == 0:
            write_log(detections)

        # FPS
        curr_time = time.time()
        fps       = 1.0 / (curr_time - prev_time + 1e-9)
        prev_time = curr_time

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[Main] Sistem dihentikan.")


if __name__ == "__main__":
    main()