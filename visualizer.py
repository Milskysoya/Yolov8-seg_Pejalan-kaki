# visualizer.py
# Modul visualisasi hasil deteksi pejalan kaki.
# Nama class dipertahankan (FishVisualizer) agar kompatibel dengan main.py.

import cv2
import numpy as np
from config import DETECTION_BOX_COLOR, HUD_WIDTH, HUD_HEIGHT


class FishVisualizer:
    """
    Visualisasi deteksi pejalan kaki: mask segmentasi, bounding box,
    label confidence, dan warna baju.
    """

    def draw_detections(self, frame, detections):
        """
        Gambar hasil deteksi ke frame:
        - Mask transparan dari segmentasi YOLOv8
        - Bounding box
        - Label: confidence & warna baju
        """
        overlay = frame.copy()

        for det in detections:
            contour   = det["contour"]
            conf      = det["confidence"]
            x1, y1, x2, y2 = det["bbox"]
            shirt_color = det["shirt_color"]

            # 1. Mask transparan
            if len(contour) >= 3:
                pts = contour.reshape((-1, 1, 2)).astype(np.int32)
                cv2.fillPoly(overlay, [pts], DETECTION_BOX_COLOR)
                cv2.polylines(frame, [pts], isClosed=True,
                              color=DETECTION_BOX_COLOR, thickness=2)

            # 2. Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), DETECTION_BOX_COLOR, 1)

            # 3. Label
            label_conf  = f"Person | conf: {conf:.2f}"
            label_color = f"Baju: {shirt_color}"
            label_y = max(y1 - 10, 20)

            cv2.putText(frame, label_conf,
                        (x1, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, DETECTION_BOX_COLOR, 2)
            cv2.putText(frame, label_color,
                        (x1, label_y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Efek transparansi mask
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        return frame

    def draw_hud(self, frame, detections, fps):
        """
        Gambar HUD (Heads-Up Display) di sudut kiri atas frame.
        Menampilkan: mode, jumlah pejalan kaki, FPS, dan daftar warna baju.
        """
        h, w = frame.shape[:2]
        total = len(detections)

        # Hitung tinggi HUD secara dinamis agar muat daftar warna
        hud_h = HUD_HEIGHT + max(0, total - 1) * 18
        cv2.rectangle(frame, (0, 0), (HUD_WIDTH, hud_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 0), (HUD_WIDTH, hud_h), (50, 50, 50), 1)

        cv2.putText(frame, "MODE: LIVE INFERENCE", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 2)
        cv2.putText(frame, f"Pejalan Kaki: {total}", (10, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        # Daftar warna baju tiap orang
        for idx, det in enumerate(detections):
            color_text = f"  #{idx+1}: {det['shirt_color']}"
            cv2.putText(frame, color_text, (10, 86 + idx * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        # Hint keluar
        cv2.putText(frame, "Q: Keluar", (w - 100, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        return frame
