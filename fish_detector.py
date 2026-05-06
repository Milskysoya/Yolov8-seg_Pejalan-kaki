# fish_detector.py
# Modul deteksi pejalan kaki menggunakan YOLOv8-seg.
# Nama file dipertahankan agar kompatibel dengan main.py.

import cv2
import numpy as np
from config import MODEL_PATH, MODEL_CONFIDENCE, MODEL_IOU, MODEL_IMGSZ, SHIRT_COLORS

# COCO class ID untuk "person"
PERSON_CLASS_ID = 0


def get_color_name(b, g, r):
    """Mengonversi nilai BGR ke nama warna terdekat berdasarkan jarak Euclidean."""
    min_dist = float('inf')
    color_name = "Tidak Diketahui"

    for name, (cb, cg, cr) in SHIRT_COLORS.items():
        dist = (b - cb) ** 2 + (g - cg) ** 2 + (r - cr) ** 2
        if dist < min_dist:
            min_dist = dist
            color_name = name

    return color_name


class FishDetector:
    """
    Detektor pejalan kaki berbasis YOLOv8-seg.
    Nama class dipertahankan (FishDetector) agar kompatibel dengan main.py.
    """

    def __init__(self, frame_w=1280, frame_h=720):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            self.model = YOLO(MODEL_PATH)
            print(f"[Detector] Model berhasil diload: {MODEL_PATH}")
        except Exception as e:
            print(f"[Detector] ERROR load model: {e}")
            print("Pastikan ultralytics terinstall: pip install ultralytics")

    def _extract_shirt_color(self, frame, x1, y1, x2, y2):
        """
        Mengekstrak warna dominan baju dari area torso pejalan kaki.
        Area torso: 20%-50% tinggi bounding box, 30%-70% lebar bounding box.
        """
        torso_y1 = y1 + int((y2 - y1) * 0.20)
        torso_y2 = y1 + int((y2 - y1) * 0.50)
        torso_x1 = x1 + int((x2 - x1) * 0.30)
        torso_x2 = x2 - int((x2 - x1) * 0.30)

        if torso_y2 <= torso_y1 or torso_x2 <= torso_x1:
            return "Tidak Diketahui"

        roi = frame[torso_y1:torso_y2, torso_x1:torso_x2]
        if roi.size == 0:
            return "Tidak Diketahui"

        avg_color = np.mean(roi.reshape(-1, 3), axis=0)
        b, g, r = int(avg_color[0]), int(avg_color[1]), int(avg_color[2])
        return get_color_name(b, g, r)

    def detect(self, frame):
        """
        Menjalankan deteksi pejalan kaki pada frame.

        Returns:
            list[dict]: Setiap dict berisi:
                - contour     : np.ndarray kontur segmentasi
                - bbox        : (x1, y1, x2, y2)
                - confidence  : float
                - center      : (cx, cy)
                - shirt_color : str nama warna baju
        """
        detections = []
        if self.model is None:
            return detections

        try:
            results = self.model(
                frame,
                conf=MODEL_CONFIDENCE,
                iou=MODEL_IOU,
                imgsz=MODEL_IMGSZ,
                verbose=False,
                classes=[PERSON_CLASS_ID],  # Filter langsung di model, lebih efisien
            )

            for result in results:
                if result.masks is None:
                    continue

                masks = result.masks.xy
                boxes = result.boxes

                for i, contour in enumerate(masks):
                    if len(contour) < 3:
                        continue

                    contour_np = contour.astype(np.int32)
                    x1, y1, x2, y2 = map(int, boxes.xyxy[i])
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    conf = float(boxes.conf[i])
                    shirt_color = self._extract_shirt_color(frame, x1, y1, x2, y2)

                    detections.append({
                        "contour":     contour_np,
                        "bbox":        (x1, y1, x2, y2),
                        "confidence":  round(conf, 2),
                        "center":      (cx, cy),
                        "shirt_color": shirt_color,
                    })

        except Exception as e:
            print(f"[Detector] Error inferensi: {e}")

        return detections
