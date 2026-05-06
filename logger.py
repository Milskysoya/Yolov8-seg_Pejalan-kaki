import csv
import os
import time
from config import LOG_FILE

LOG_HEADER = [
    "timestamp",        # Waktu deteksi
    "pedestrian_id",    # Nomor urut pejalan kaki dalam frame (1, 2, 3, ...)
    "confidence",       # Confidence score model
    "center_x",         # Koordinat tengah X (pixel)
    "center_y",         # Koordinat tengah Y (pixel)
    "bbox_x1",          # Bounding box kiri atas X
    "bbox_y1",          # Bounding box kiri atas Y
    "bbox_x2",          # Bounding box kanan bawah X
    "bbox_y2",          # Bounding box kanan bawah Y
    "shirt_color",      # Warna dominan baju/tubuh
]


def init_log():
    """
    Inisialisasi file log CSV dengan header baru.
    Jika file sudah ada dengan format lama, otomatis direset.
    """
    os.makedirs(os.path.dirname(LOG_FILE) if os.path.dirname(LOG_FILE) else ".", exist_ok=True)

    needs_reset = False
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            first_line = f.readline().strip()
        if first_line != ",".join(LOG_HEADER):
            print(f"[Log] Format lama terdeteksi, mereset {LOG_FILE}...")
            needs_reset = True

    if needs_reset or not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(LOG_HEADER)
        print(f"[Log] File log diinisialisasi: {LOG_FILE}")


def write_log(detections):
    """
    Tulis satu baris per pejalan kaki yang terdeteksi ke CSV.

    Args:
        detections: list[dict] hasil dari FishDetector.detect()
    """
    if not detections:
        return

    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        for idx, det in enumerate(detections, start=1):
            cx, cy = det["center"]
            x1, y1, x2, y2 = det["bbox"]
            writer.writerow([
                timestamp,
                idx,
                det["confidence"],
                cx,
                cy,
                x1,
                y1,
                x2,
                y2,
                det["shirt_color"],
            ])