# config.py
# Konfigurasi Sistem Deteksi Pejalan Kaki & Warna Baju
# Universitas Brawijaya - 2026

# --- MODE SISTEM ---
# "simulation" : tanpa model .pt, gunakan mock detection (untuk development)
# "inference"  : gunakan model YOLOv8-seg yang sudah ditraining
SYSTEM_MODE = "inference"

# --- PENGATURAN KAMERA ---
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# --- PENGATURAN MODEL YOLOv8-seg ---
MODEL_PATH = "yolov8n-seg.pt"
MODEL_CONFIDENCE = 0.5
MODEL_IOU = 0.45
MODEL_IMGSZ = 640

# --- KLASIFIKASI WARNA BAJU ---
# Nama warna yang dikenali sistem (BGR)
SHIRT_COLORS = {
    "Merah":     (0,   0,   255),
    "Hijau":     (0,   255, 0),
    "Biru":      (255, 0,   0),
    "Kuning":    (0,   255, 255),
    "Putih":     (255, 255, 255),
    "Hitam":     (0,   0,   0),
    "Abu-abu":   (128, 128, 128),
    "Biru Muda": (255, 255, 0),
    "Ungu":      (128, 0,   128),
    "Oranye":    (0,   165, 255),
}

# Warna bounding box per deteksi (BGR) - hijau terang
DETECTION_BOX_COLOR = (50, 255, 50)

# --- VISUALISASI ---
WINDOW_NAME_MAIN = "Pedestrian Detection - Edge Inference"
HUD_WIDTH = 300
HUD_HEIGHT = 90

# --- LOGGING ---
LOG_ENABLED = True
LOG_FILE = "detection_log.csv"
LOG_INTERVAL_FRAMES = 30  # Tulis log setiap N frame

# --- BACKEND REST API (belum aktif) ---
BACKEND_ENABLED = False
BACKEND_API_URL = "http://localhost:8000/api/v1"
