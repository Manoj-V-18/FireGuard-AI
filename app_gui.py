import sys
import os
import logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("absl").setLevel(logging.ERROR)

"""
🔥 Fire & Smoke Detection - Complete Tkinter GUI Application
=============================================================
All-in-one GUI with:
  - Sample Data Generation
  - Model Training (with live progress)
  - CCTV Simulation (fire / smoke / normal frames)
  - Real-time Prediction & Alert Panel
"""

import os

import threading
import time
import random
import queue
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog
from tkinter import font as tkfont

import numpy as np

# ── PIL (required) ──────────────────────────────────────────────────────────
try:
    from PIL import Image, ImageTk, ImageDraw, ImageFilter
    PIL_OK = True
except ImportError:
    PIL_OK = False

# ── Keras / TensorFlow (needed for training) ─────────────────────────────────
# Strategy: try standalone keras 3.x first (no TF needed), then fall back to TF
keras = None
layers = None
models = None
Adam = None
TF_OK = False
_KERAS_BACKEND = "none"

try:
    # ── Option A: standalone keras 3.x (pip install keras) ──────────────────
    import keras as _keras_pkg
    from keras import layers, models
    try:
        from keras.optimizers import Adam
    except ImportError:
        from keras.optimizers.legacy import Adam  # older builds
    keras = _keras_pkg
    TF_OK = True
    _KERAS_BACKEND = "keras-standalone"
except Exception as _ka_err:
    pass  # will try TF next

if not TF_OK:
    try:
        # ── Option B: TensorFlow bundled keras ───────────────────────────────
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers, models
        from tensorflow.keras.optimizers import Adam
        TF_OK = True
        _KERAS_BACKEND = "tf.keras"
    except Exception as _tf_err:
        TF_OK = False

# Safe callback base class (works even when keras is absent)
if TF_OK and keras is not None:
    try:
        _CallbackBase = keras.callbacks.Callback
    except Exception:
        class _CallbackBase: pass
else:
    class _CallbackBase: pass

# ── OpenCV (optional) ────────────────────────────────────────────────────────
try:
    import cv2
    CV2_OK = True
except Exception:
    CV2_OK = False

# ── sklearn (optional) ───────────────────────────────────────────────────────
try:
    from sklearn.model_selection import train_test_split
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
IMG_SIZE       = 128
BATCH_SIZE     = 16
NUM_EPOCHS     = 20
NUM_CLASSES    = 3
LEARNING_RATE  = 0.001
DATASET_DIR    = "FOREST_FIRE_SMOKE_AND_NON_FIRE_DATASET/train"
MODEL_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH     = os.path.join(MODEL_DIR, "fire_smoke_model.h5")
IMAGES_PER_CLS = 150   # 150 per class = 450 total (was 60)

CLASS_LABELS = {0: "🔥 Fire", 1: "✅ Normal", 2: "🌫️ Smoke"}
CLASS_COLORS = {0: "#FF3B30", 1: "#34C759", 2: "#8E8E93"}   # iOS-style palette

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR THEME
# ─────────────────────────────────────────────────────────────────────────────
BG       = "#0D0D0D"
BG2      = "#1A1A2E"
BG3      = "#16213E"
ACCENT   = "#E94560"
ACCENT2  = "#0F3460"
TEXT     = "#EAEAEA"
TEXT2    = "#A0A0B0"
SUCCESS  = "#34C759"
WARNING  = "#FF9F0A"
DANGER   = "#FF3B30"
CARD_BG  = "#1E1E2E"

# ─────────────────────────────────────────────────────────────────────────────
# UTILITY: SYNTHETIC FRAME GENERATOR  (no camera needed)
# ─────────────────────────────────────────────────────────────────────────────

def make_fire_frame(t: float) -> np.ndarray:
    """Generate a realistic-looking synthetic 'fire' frame."""
    h, w = 360, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Dark smoky background
    for y in range(h):
        factor = y / h
        img[y, :] = [int(10 + 20 * factor), int(5 + 10 * factor), 0]

    # Flame gradient bands with flicker
    flicker = 0.8 + 0.2 * np.sin(t * 8)
    for i in range(40):
        cx = random.randint(200, 440)
        cy = random.randint(180, 360)
        rad = random.randint(20, 90)
        r_val = min(255, int(220 * flicker) + random.randint(-30, 30))
        g_val = min(255, int(80 * flicker) + random.randint(-20, 20))
        for fy in range(max(0, cy - rad), min(h, cy + rad)):
            for fx in range(max(0, cx - rad), min(w, cx + rad)):
                dist = np.sqrt((fx - cx)**2 + (fy - cy)**2)
                if dist < rad:
                    alpha = 1 - dist / rad
                    img[fy, fx, 0] = min(255, img[fy, fx, 0] + int(r_val * alpha))
                    img[fy, fx, 1] = min(255, img[fy, fx, 1] + int(g_val * alpha))

    # Add noise
    noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def make_smoke_frame(t: float) -> np.ndarray:
    h, w = 360, 640
    img = np.full((h, w, 3), [30, 28, 25], dtype=np.uint8)

    density = 0.5 + 0.5 * np.sin(t * 1.5)
    for i in range(25):
        cx = random.randint(0, w)
        cy = random.randint(0, h)
        rad = random.randint(60, 140)
        gray = int(120 + 80 * density) + random.randint(-20, 20)
        gray = np.clip(gray, 60, 210)
        for fy in range(max(0, cy - rad), min(h, cy + rad)):
            for fx in range(max(0, cx - rad), min(w, cx + rad)):
                dist = np.sqrt((fx - cx)**2 + (fy - cy)**2)
                if dist < rad:
                    alpha = (1 - dist / rad) * 0.3
                    img[fy, fx] = np.clip(
                        img[fy, fx].astype(np.float32) * (1 - alpha) + gray * alpha,
                        0, 255
                    ).astype(np.uint8)

    noise = np.random.randint(-8, 8, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def make_normal_frame(t: float) -> np.ndarray:
    h, w = 360, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky
    for y in range(h // 2):
        factor = y / (h // 2)
        img[y, :] = [int(135 + 50 * factor), int(160 + 50 * factor), int(230 - 30 * factor)]

    # Ground
    img[h // 2:, :] = [60, 100, 55]

    # Simple building shapes
    for bx, bw, bh_frac in [(80, 60, 0.3), (200, 80, 0.45), (380, 70, 0.35), (520, 90, 0.4)]:
        bh = int(h * bh_frac)
        img[h - bh:h, bx:bx + bw] = [90, 95, 110]

        # Windows
        for wy in range(h - bh + 8, h - 10, 20):
            for wx in range(bx + 5, bx + bw - 5, 15):
                if random.random() > 0.3:
                    img[wy:wy + 10, wx:wx + 8] = [250, 230, 150]

    # Sun / light effect
    sun_x, sun_y = int(w * 0.8 + 30 * np.sin(t * 0.1)), 60
    for fy in range(max(0, sun_y - 25), min(h, sun_y + 25)):
        for fx in range(max(0, sun_x - 25), min(w, sun_x + 25)):
            dist = np.sqrt((fx - sun_x)**2 + (fy - sun_y)**2)
            if dist < 25:
                img[fy, fx] = [255, 240, 100]

    noise = np.random.randint(-5, 5, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def _get_ds_img(idx):
    cls_name = ['fire', 'smoke', 'normal'][idx]
    d = os.path.join(DATASET_DIR, cls_name)
    if os.path.isdir(d):
        fs = [f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if fs:
            try:
                img = Image.open(os.path.join(d, random.choice(fs))).convert('RGB').resize((640, 360))
                return np.array(img)[:, :, ::-1]
            except: pass
    arr = np.zeros((360, 640, 3), dtype=np.uint8)
    if idx == 0: arr[:, :] = [0, 0, 255]
    elif idx == 1: arr[:, :] = [150, 150, 150]
    else: arr[:, :] = [0, 255, 0]
    return arr

FRAME_MAKERS = [lambda t: _get_ds_img(0), lambda t: _get_ds_img(1), lambda t: _get_ds_img(2)]


# ─────────────────────────────────────────────────────────────────────────────
# SAMPLE DATA GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_sample_data(log_q: queue.Queue) -> None:
    """Generate high-quality synthetic dataset with realistic variation."""
    os.makedirs(DATASET_DIR, exist_ok=True)

    specs = {
        'fire':   _gen_fire_image,
        'smoke':  _gen_smoke_image,
        'normal': _gen_normal_image,
    }
    total_created = 0
    for class_name, gen_fn in specs.items():
        class_dir = os.path.join(DATASET_DIR, class_name)
        os.makedirs(class_dir, exist_ok=True)
        created = 0
        for i in range(IMAGES_PER_CLS):
            path = os.path.join(class_dir, f"{class_name}_{i:04d}.jpg")
            if os.path.exists(path):
                continue
            arr = gen_fn(i)
            Image.fromarray(arr, 'RGB').save(path, quality=90)
            created += 1
            total_created += 1
        log_q.put(f"  ✅ {class_name:10s} – {len(os.listdir(class_dir))} images ready")
        time.sleep(0.02)

    log_q.put(f"\n📦 Dataset ready: {total_created} new images created")
    log_q.put("DONE_DATA")


def _gen_fire_image(idx: int) -> np.ndarray:
    """Realistic fire: orange/red/yellow blobs on dark background."""
    arr = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    # Dark background (night fire scenario)
    bg = random.randint(5, 30)
    arr[:, :] = [bg, bg // 2, 0]
    # Fire blobs
    n_blobs = random.randint(5, 15)
    for _ in range(n_blobs):
        cx, cy = random.randint(10, IMG_SIZE-10), random.randint(10, IMG_SIZE-10)
        rad = random.randint(8, 30)
        for py in range(max(0, cy-rad), min(IMG_SIZE, cy+rad)):
            for px in range(max(0, cx-rad), min(IMG_SIZE, cx+rad)):
                d = np.sqrt((px-cx)**2 + (py-cy)**2)
                if d < rad:
                    alpha = 1 - d/rad
                    arr[py,px,0] = min(255, arr[py,px,0] + int(random.randint(180,255)*alpha))
                    arr[py,px,1] = min(255, arr[py,px,1] + int(random.randint(40,120)*alpha))
                    arr[py,px,2] = 0
    noise = np.random.randint(-15, 15, arr.shape, dtype=np.int16)
    return np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _gen_smoke_image(idx: int) -> np.ndarray:
    """Realistic smoke: non-uniform gray, semi-transparent, dark background."""
    # Start with dark scene (smoke obscures background)
    base = random.randint(15, 40)
    arr = np.full((IMG_SIZE, IMG_SIZE, 3), base, dtype=np.uint8)
    # Smoke puffs: non-uniform gray blobs
    n_puffs = random.randint(8, 20)
    for _ in range(n_puffs):
        cx, cy = random.randint(0, IMG_SIZE), random.randint(0, IMG_SIZE)
        rad = random.randint(15, 45)
        gray_val = random.randint(80, 180)
        for py in range(max(0, cy-rad), min(IMG_SIZE, cy+rad)):
            for px in range(max(0, cx-rad), min(IMG_SIZE, cx+rad)):
                d = np.sqrt((px-cx)**2 + (py-cy)**2)
                if d < rad:
                    alpha = (1 - d/rad) * random.uniform(0.3, 0.7)
                    arr[py,px] = np.clip(
                        arr[py,px].astype(np.float32)*(1-alpha) + gray_val*alpha,
                        0, 255).astype(np.uint8)
    noise = np.random.randint(-10, 10, arr.shape, dtype=np.int16)
    return np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _gen_normal_image(idx: int) -> np.ndarray:
    """Normal scenes: varied colors, bright, NO orange-red dominance.
       Includes: blue sky, green grass, white walls, indoor scenes.
    """
    scene = idx % 4
    arr = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    if scene == 0:   # Blue sky
        arr[:, :] = [random.randint(100,160), random.randint(150,210), random.randint(200,255)]
    elif scene == 1: # Green outdoor
        arr[:IMG_SIZE//2, :] = [100, 160, 220]   # sky
        arr[IMG_SIZE//2:, :] = [random.randint(40,80), random.randint(100,160), random.randint(40,80)]
    elif scene == 2: # White/gray wall (like your webcam background)
        g = random.randint(160, 230)
        arr[:, :] = [g, g, g]
    else:            # Indoor warm light (NOT fire - lower saturation)
        arr[:, :] = [random.randint(180,220), random.randint(160,200), random.randint(130,170)]
    noise = np.random.randint(-20, 20, arr.shape, dtype=np.int16)
    return np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_model():
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.2),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.2),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING RUNNER  (runs in a background thread)
# ─────────────────────────────────────────────────────────────────────────────

class TkEpochCallback(_CallbackBase):
    def __init__(self, log_q, progress_q, total_epochs):
        super().__init__()
        self.log_q = log_q
        self.progress_q = progress_q
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        acc = logs.get('accuracy', 0) * 100
        val_acc = logs.get('val_accuracy', 0) * 100
        loss = logs.get('loss', 0)
        msg = (f"  Epoch {epoch+1:2d}/{self.total_epochs}  →  "
               f"acc: {acc:.1f}%  val_acc: {val_acc:.1f}%  loss: {loss:.4f}")
        self.log_q.put(msg)
        pct = int((epoch + 1) / self.total_epochs * 100)
        self.progress_q.put(("training", pct))


def run_training(log_q: queue.Queue, progress_q: queue.Queue) -> None:
    """Full training pipeline executed in a background thread."""
    try:
        if not TF_OK:
            log_q.put("❌ TensorFlow not found. Please install it: pip install tensorflow")
            log_q.put("DONE_TRAIN_FAIL")
            return

        # ── Load images ──────────────────────────────────────────────────────
        log_q.put("\n📂 Loading dataset …")
        X, y = [], []
        # Sorted alphabetical: fire=0, non fire=1, Smoke=2
        class_map = {'fire': 0, 'non fire': 1, 'Smoke': 2}
        for cls_name, cls_idx in class_map.items():
            cls_dir = os.path.join(DATASET_DIR, cls_name)
            if not os.path.isdir(cls_dir):
                log_q.put(f"  ⚠️  Missing folder: {cls_dir}")
                continue
            files = [f for f in os.listdir(cls_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:500]
            log_q.put(f"  Loading {len(files)} images from '{cls_name}' …")
            for i, fname in enumerate(files):
                path = os.path.join(cls_dir, fname)
                try:
                    img = Image.open(path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
                    arr = np.array(img, dtype=np.float32) / 255.0
                    X.append(arr)
                    y.append(cls_idx)
                except Exception:
                    pass
                if i % 100 == 0 and i > 0:
                    progress_q.put(("training", int(cls_idx * 12 + (i / len(files)) * 12)))
            log_q.put(f"  ✅ '{cls_name}': {len([v for v in y if v == cls_idx])} loaded")

        if len(X) < 10:
            log_q.put("❌ Not enough images. Please generate sample data first!")
            log_q.put("DONE_TRAIN_FAIL")
            return

        X = np.array(X, dtype=np.float32)
        # to_categorical: works in all keras/tf versions by using numpy directly
        y_arr = np.array(y, dtype=np.int32)
        y_cat = np.eye(NUM_CLASSES, dtype=np.float32)[y_arr]

        log_q.put(f"  ✅ Total images loaded: {len(X)}")
        progress_q.put(("training", 5))

        # ── Split ─────────────────────────────────────────────────────────────
        if SKLEARN_OK:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y_cat, test_size=0.2, random_state=42,
                stratify=np.argmax(y_cat, axis=1)
            )
        else:
            split = int(len(X) * 0.8)
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y_cat[:split], y_cat[split:]

        log_q.put(f"  Train: {len(X_train)}  Val: {len(X_val)}")
        progress_q.put(("training", 10))

        # ── Build model ───────────────────────────────────────────────────────
        log_q.put("\n🧠 Building CNN model …")
        model = build_model()
        log_q.put(f"  Parameters: {model.count_params():,}")
        progress_q.put(("training", 15))

        # ── Train ─────────────────────────────────────────────────────────────
        log_q.put(f"\n🚀 Training for {NUM_EPOCHS} epochs …\n")
        cb = TkEpochCallback(log_q, progress_q, NUM_EPOCHS)
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=NUM_EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[cb],
            verbose=0
        )

        # ── Save ──────────────────────────────────────────────────────────────
        os.makedirs(MODEL_DIR, exist_ok=True)
        model.save(MODEL_PATH)
        log_q.put(f"\n💾 Model saved → {MODEL_PATH}")
        log_q.put("\n✅ Training complete!  Ready for CCTV simulation.")
        progress_q.put(("training", 100))
        log_q.put("DONE_TRAIN_OK")

    except Exception as exc:
        import traceback
        log_q.put(f"\n❌ Error: {exc}")
        log_q.put(traceback.format_exc())
        log_q.put("DONE_TRAIN_FAIL")


# ─────────────────────────────────────────────────────────────────────────────
# PROCESS FRAME API
# Contract:
#   Input : RGB numpy array (any size)
#   Output: dict with keys:
#     status    – "fire" | "smoke" | "normal" | "unknown"
#     alert     – True if fire or smoke, False otherwise
#     alertType – "Fire" | "Smoke" | None
# Rules:
#   - Fire takes priority over smoke
#   - If top confidence < CONFIDENCE_THRESHOLD → "unknown", no alert
#   - Probabilities are NEVER exposed in the output dict
# ─────────────────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD     = 0.25
FIRE_AREA_HIGH_THRESHOLD = 0.12   # 12%: enough for real fire, too high for skin patches
BRIGHTNESS_THRESHOLD     = 999    # disabled


def detect_fire_intensity(frame_rgb: np.ndarray):
    """
    Dual-range HSV fire detection that excludes skin tones.
    Skin: hue 5-20, saturation LOW (0.2-0.5), medium brightness
    Fire: hue 0-35, saturation HIGH (>0.7), high brightness OR dark night fire
    """
    if not CV2_OK:
        return 0.0, 0.0, None
    bgr = frame_rgb[:, :, ::-1].copy()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Bright fire: high saturation (>180) excludes skin (skin sat ~50-130)
    mask1 = cv2.inRange(hsv, np.array([0,  180, 150], dtype=np.uint8),
                              np.array([35, 255, 255], dtype=np.uint8))
    # Dark/night fire: still needs decent saturation (>120)
    mask2 = cv2.inRange(hsv, np.array([0,  120, 60],  dtype=np.uint8),
                              np.array([22, 255, 180], dtype=np.uint8))

    mask = cv2.morphologyEx(cv2.bitwise_or(mask1, mask2),
                            cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # larger kernel removes skin noise

    fire_ratio = np.sum(mask > 0) / (frame_rgb.shape[0] * frame_rgb.shape[1])
    brightness = float(frame_rgb.mean())
    overlay = frame_rgb.copy()
    overlay[mask > 0] = [255, 80, 0]
    return fire_ratio, brightness, overlay


def detect_smoke_intensity(frame_rgb: np.ndarray) -> float:
    """
    Smoke detection tuned for real outdoor/CCTV smoke scenes.
    Smoke is white/gray, low saturation, covers large area non-uniformly.
    Key fix: do NOT suppress bright smoke (white smoke is still smoke).
    """
    img = frame_rgb.astype(np.float32)
    r, g, b = img[:,:,0], img[:,:,1], img[:,:,2]
    mean_bright = (r + g + b) / 3.0
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    saturation = (max_c - min_c) / (max_c + 1e-6)

    # ── Suppress: pure white uniform background (indoor white wall) ─────────
    # Only suppress if >70% of image is uniformly bright AND very low saturation
    white_ratio = float(((mean_bright > 220) & (saturation < 0.05)).mean())
    if white_ratio > 0.70:
        return 0.0

    # ── Suppress: spatially uniform = plain wall, NOT smoke ─────────────────
    # Real smoke is non-uniform across the frame
    h, w = mean_bright.shape
    patch_means = []
    for pi in range(4):
        for pj in range(4):
            patch = mean_bright[pi*h//4:(pi+1)*h//4, pj*w//4:(pj+1)*w//4]
            patch_means.append(float(patch.mean()))
    patch_std = float(np.std(patch_means))
    # Only suppress if extremely uniform (std < 4) — plain wall
    if patch_std < 4.0:
        return 0.0

    # ── Smoke: low saturation pixels covering large area ────────────────────
    # White/gray smoke: saturation < 0.20, any brightness > 30
    smoke_mask = (saturation < 0.20) & (mean_bright > 30)
    smoke_ratio = float(smoke_mask.mean())

    return smoke_ratio if smoke_ratio > 0.30 else 0.0


def _heuristic_predict(frame_rgb: np.ndarray) -> np.ndarray:
    """
    Color-feature heuristic. Class order: fire=0, normal=1, smoke=2.

    Decision logic:
      fire   → orange/red HSV pixels dominate (any brightness level)
      smoke  → large gray coverage, low saturation, mid brightness, NOT white
      normal → colorful scene, white/bright scene, or no fire/smoke signal
    """
    fire_ratio, _, _ = detect_fire_intensity(frame_rgb)
    smoke_ratio      = detect_smoke_intensity(frame_rgb)

    # ── FIRE ──────────────────────────────────────────────────────────────────
    if fire_ratio > 0.08:  # raised to avoid skin false positives
        conf = min(0.97, 0.65 + fire_ratio * 3.0)
        rest = 1.0 - conf
        return np.array([conf, rest * 0.85, rest * 0.15], dtype=np.float32)

    # ── SMOKE ─────────────────────────────────────────────────────────────────
    if smoke_ratio > 0.40:
        conf = min(0.93, 0.55 + smoke_ratio * 0.9)
        rest = 1.0 - conf
        return np.array([rest * 0.10, rest * 0.90, conf], dtype=np.float32)

    # ── NORMAL (default — white walls, colorful scenes, outdoor, indoor) ──────
    return np.array([0.03, 0.93, 0.04], dtype=np.float32)


def process_frame(probs: np.ndarray, frame_rgb: np.ndarray = None) -> dict:
    """
    Final classification pipeline.
    Priority order:
      1. HSV fire pixels  → FIRE HIGH RISK  (beats model)
      2. Model confidence → use model label
      3. Low confidence + some fire pixels → FIRE HIGH RISK
      4. Low confidence + smoke pixels     → SMOKE
      5. Low confidence + white/normal     → NORMAL (not unknown)
    """
    fire_p   = float(probs[0])
    normal_p = float(probs[1])
    smoke_p  = float(probs[2])
    top_conf = max(fire_p, normal_p, smoke_p)

    fire_ratio, brightness, overlay = 0.0, 0.0, None
    smoke_ratio = 0.0
    if frame_rgb is not None:
        fire_ratio, brightness, overlay = detect_fire_intensity(frame_rgb)
        smoke_ratio = detect_smoke_intensity(frame_rgb)

    # ── Priority 1: Strong HSV fire signal → always FIRE ─────────────────────
    if fire_ratio > FIRE_AREA_HIGH_THRESHOLD:
        label, risk = "fire", "HIGH"

    # ── Priority 2: Model is confident ───────────────────────────────────────
    elif top_conf >= CONFIDENCE_THRESHOLD:
        if fire_p == top_conf:
            label, risk = "fire", "HIGH"
        elif smoke_p == top_conf:
            label, risk = "smoke", "MEDIUM"
        else:
            label, risk = "normal", "NONE"

    # ── Priority 3: Model uncertain → use HSV color features ─────────────────
    else:
        if fire_ratio > 0.06:          # meaningful fire pixels (not skin)
            label, risk = "fire", "HIGH"
        elif smoke_ratio > 0.40:       # large gray coverage
            label, risk = "smoke", "MEDIUM"
        else:
            label, risk = "normal", "NONE"   # white walls, normal scenes

    # ── Safety: model says fire but zero HSV evidence → demote to normal ─────
    if label == "fire" and fire_ratio < 0.02 and normal_p > 0.40:
        label, risk = "normal", "NONE"

    alert_map = {
        ("fire",  "HIGH"):   (True,  "Fire",  "FIRE ALERT - IMMEDIATE ACTION"),
        ("smoke", "MEDIUM"): (True,  "Smoke", "WARNING - SMOKE DETECTED"),
        ("normal","NONE"):   (False, None,    "NORMAL"),
        ("unknown","NONE"):  (False, None,    "UNKNOWN - MONITORING"),
    }
    is_alert, alert_type, alert_msg = alert_map.get((label, risk), (False, None, "NORMAL"))
    return {"status": label, "risk": risk, "alert": is_alert,
            "alertType": alert_type, "alertMsg": alert_msg,
            "fire_ratio": fire_ratio, "overlay": overlay}


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTOR  (wraps either a real TF model or a dummy softmax)
# ─────────────────────────────────────────────────────────────────────────────

class Predictor:
    def __init__(self):
        self.model = None
        self.last_latency_ms = 0.0
        self._try_load()

    def _try_load(self):
        if not TF_OK:
            return
        if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1000:
            try:
                self.model = keras.models.load_model(MODEL_PATH, compile=False)
            except Exception:
                self.model = None

    def reload(self):
        self._try_load()

    def predict(self, frame_rgb_np: np.ndarray) -> np.ndarray:
        """Return raw probability array [fire, normal, smoke] — alphabetical order."""
        t0 = time.perf_counter()
        if self.model is not None:
            # Resize and normalize — same pipeline as training
            img = np.array(
                Image.fromarray(frame_rgb_np).resize((IMG_SIZE, IMG_SIZE)),
                dtype=np.float32
            ) / 255.0
            probs = self.model.predict(np.expand_dims(img, 0), verbose=0)[0]
        else:
            # Fallback: HSV heuristic (fire=0, normal=1, smoke=2)
            probs = _heuristic_predict(frame_rgb_np)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return probs


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APPLICATION WINDOW
# ─────────────────────────────────────────────────────────────────────────────

class FireDetectionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🔥 Fire & Smoke CCTV Detection  –  AI Monitoring System")
        self.geometry("1280x800")
        self.minsize(1100, 700)
        self.configure(bg=BG)
        self.resizable(True, True)

        # State
        self.sim_running     = False
        self.sim_thread      = None
        self.sim_mode        = tk.IntVar(value=-1)
        self.current_frame   = None
        self.alert_count     = 0
        self.frame_count     = 0
        self.predictor       = Predictor()
        self.log_q           = queue.Queue()
        self.progress_q      = queue.Queue()
        self._sim_t          = 0.0
        # Frame consistency counters (require N consecutive frames before alert)
        self._fire_streak    = 0
        self._smoke_streak   = 0
        self._STREAK_NEEDED  = 5   # frames needed to confirm detection

        self._setup_fonts()
        self._build_ui()
        self._poll_queues()
        self._update_status_bar()

    # ─── Fonts ────────────────────────────────────────────────────────────────
    def _setup_fonts(self):
        self.font_title  = tkfont.Font(family="Segoe UI", size=13, weight="bold")
        self.font_body   = tkfont.Font(family="Segoe UI", size=10)
        self.font_mono   = tkfont.Font(family="Consolas",  size=9)
        self.font_big    = tkfont.Font(family="Segoe UI", size=22, weight="bold")
        self.font_med    = tkfont.Font(family="Segoe UI", size=11)
        self.font_small  = tkfont.Font(family="Segoe UI", size=8)

    # ─── UI LAYOUT ────────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── Header bar ────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=ACCENT2, height=52)
        hdr.pack(fill='x', side='top')
        hdr.pack_propagate(False)
        tk.Label(hdr, text="🔥 Fire & Smoke AI Detection  |  CCTV Monitoring System",
                 font=self.font_title, fg=TEXT, bg=ACCENT2).pack(side='left', padx=20, pady=14)
        self.status_dot = tk.Label(hdr, text="⬤ OFFLINE", font=self.font_body,
                                   fg=TEXT2, bg=ACCENT2)
        self.status_dot.pack(side='right', padx=20)

        # ── Notebook (tabs) ────────────────────────────────────────────────────
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure("TNotebook",         background=BG,    borderwidth=0)
        style.configure("TNotebook.Tab",     background=BG3,   foreground=TEXT2,
                        padding=[16, 8],     font=("Segoe UI", 10))
        style.map("TNotebook.Tab",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", "white")])

        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True, padx=0, pady=0)

        self.tab_sim  = tk.Frame(nb, bg=BG)
        self.tab_data = tk.Frame(nb, bg=BG)
        self.tab_train= tk.Frame(nb, bg=BG)

        nb.add(self.tab_sim,  text="  📹 CCTV Simulation  ")
        nb.add(self.tab_data, text="  📦 Sample Data       ")
        nb.add(self.tab_train,text="  🧠 Train Model       ")

        self._build_sim_tab()
        self._build_data_tab()
        self._build_train_tab()

        # ── Status bar ────────────────────────────────────────────────────────
        self.status_bar = tk.Label(self, text="Ready", font=self.font_small,
                                   fg=TEXT2, bg="#111122", anchor='w')
        self.status_bar.pack(fill='x', side='bottom', ipady=4, padx=10)

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 1 – CCTV SIMULATION
    # ═══════════════════════════════════════════════════════════════════════════
    def _build_sim_tab(self):
        t = self.tab_sim
        left  = tk.Frame(t, bg=BG)
        right = tk.Frame(t, bg=BG, width=340)
        left.pack(side='left', fill='both', expand=True, padx=(12, 6), pady=12)
        right.pack(side='right', fill='y', padx=(6, 12), pady=12)
        right.pack_propagate(False)

        # ── Camera feed canvas ────────────────────────────────────────────────
        cam_card = tk.Frame(left, bg=CARD_BG, padx=3, pady=3)
        cam_card.pack(fill='both', expand=True)
        tk.Label(cam_card, text="CCTV Camera 01  –  Live Feed",
                 font=self.font_body, fg=TEXT2, bg=CARD_BG).pack(anchor='w', padx=8, pady=(6, 2))

        self.cam_canvas = tk.Canvas(cam_card, bg="#000", highlightthickness=0)
        self.cam_canvas.pack(fill='both', expand=True, padx=4, pady=4)

        # Overlay items on canvas ─ created lazily
        self._cam_img_id       = None
        self._cam_label_id     = None
        self._cam_alert_id     = None
        self._cam_timestamp_id = None

        # ── Controls row ──────────────────────────────────────────────────────
        ctrl = tk.Frame(left, bg=BG, pady=6)
        ctrl.pack(fill='x')

        self._btn_start = self._btn(ctrl, "▶  Start", SUCCESS,   self._start_sim)
        self._btn_stop  = self._btn(ctrl, "⏹  Stop",  DANGER,    self._stop_sim, state='disabled')
        for w in [self._btn_start, self._btn_stop]:
            w.pack(side='left', padx=4)

        tk.Label(ctrl, text="Source:", font=self.font_body, fg=TEXT2, bg=BG).pack(side='left', padx=(16, 4))
        self.sim_mode.set(0) # Default to webcam
        modes = [("Webcam", 0), ("Video/Image File", 1)]
        for label, val in modes:
            rb = tk.Radiobutton(ctrl, text=label, variable=self.sim_mode, value=val,
                                font=self.font_body, fg=TEXT, bg=BG,
                                selectcolor=ACCENT2, activebackground=BG,
                                activeforeground=TEXT, command=self._on_mode_change)
            rb.pack(side='left', padx=4)
            
        self.btn_pick_vid = tk.Button(ctrl, text="📂 Select Media", command=self._pick_video,
                                      bg=ACCENT2, fg="white", font=self.font_body, relief='flat', padx=8)
        self.btn_pick_vid.pack(side='left', padx=10)
        self.btn_pick_vid.pack_forget()

        # ── RIGHT PANEL ───────────────────────────────────────────────────────
        self._build_prediction_panel(right)

    def _pick_video(self):
        path = filedialog.askopenfilename(title="Select Media File", filetypes=[("Media Files", "*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png"), ("All Files", "*.*")])
        if path:
            self.video_path = path
            self.status_bar.configure(text=f"  Selected Media: {os.path.basename(path)}")

    def _build_prediction_panel(self, parent):
        # Card
        card = tk.Frame(parent, bg=CARD_BG, padx=10, pady=10)
        card.pack(fill='both', expand=True)

        tk.Label(card, text="AI Prediction", font=self.font_title, fg=TEXT, bg=CARD_BG).pack(anchor='w')
        tk.Frame(card, bg=ACCENT, height=2).pack(fill='x', pady=4)

        # Big status label (FIRE / SMOKE / NORMAL / UNKNOWN)
        self.pred_label = tk.Label(card, text="– – –", font=self.font_big,
                                   fg=TEXT, bg=CARD_BG)
        self.pred_label.pack(pady=(10, 4))

        # Alert indicator — primary output, no probabilities shown
        tk.Frame(card, bg="#333345", height=1).pack(fill='x', pady=10)
        tk.Label(card, text="Alert Status", font=self.font_body, fg=TEXT2, bg=CARD_BG).pack(anchor='w')
        self.alert_badge = tk.Label(card, text="  ALL CLEAR  ", font=self.font_med,
                                    fg="white", bg=SUCCESS,
                                    padx=8, pady=6, relief='flat')
        self.alert_badge.pack(fill='x', pady=4)

        # Stats
        tk.Frame(card, bg="#333345", height=1).pack(fill='x', pady=10)
        tk.Label(card, text="Session Stats", font=self.font_body, fg=TEXT2, bg=CARD_BG).pack(anchor='w')
        self.stat_frames_lbl  = self._stat_row(card, "Frames Processed:")
        self.stat_alerts_lbl  = self._stat_row(card, "Alerts Triggered:")
        self.stat_fps_lbl     = self._stat_row(card, "Simulation FPS:")
        self.stat_latency_lbl = self._stat_row(card, "Inference (ms):")

        # Model status indicator
        tk.Frame(card, bg="#333345", height=1).pack(fill='x', pady=10)
        self.model_status_lbl = tk.Label(card, font=self.font_small, fg=TEXT2, bg=CARD_BG,
                                         wraplength=290, justify='left')
        self.model_status_lbl.pack(anchor='w')
        self._refresh_model_label()

    def _stat_row(self, parent, label):
        row = tk.Frame(parent, bg=CARD_BG)
        row.pack(fill='x', pady=1)
        tk.Label(row, text=label, font=self.font_small, fg=TEXT2, bg=CARD_BG, width=20, anchor='w').pack(side='left')
        val = tk.Label(row, text="0", font=self.font_small, fg=TEXT, bg=CARD_BG)
        val.pack(side='left')
        return val

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 2 – SAMPLE DATA
    # ═══════════════════════════════════════════════════════════════════════════
    def _build_data_tab(self):
        t = self.tab_data
        tk.Label(t, text="📦 Generate Sample Training Data",
                 font=self.font_title, fg=TEXT, bg=BG).pack(anchor='w', padx=20, pady=(16, 4))
        tk.Label(t,
                 text=("Creates synthetic fire / smoke / normal images in the dataset/ folder.\n"
                       f"Generates {IMAGES_PER_CLS} images per class = {IMAGES_PER_CLS*3} total images."),
                 font=self.font_body, fg=TEXT2, bg=BG).pack(anchor='w', padx=20, pady=(0, 10))

        # Dataset stats card
        stats_card = tk.LabelFrame(t, text="  Dataset Status  ", font=self.font_body,
                                   fg=TEXT2, bg=CARD_BG, labelanchor='nw', padx=10, pady=8)
        stats_card.pack(fill='x', padx=20, pady=4)

        self.ds_stat_labels = {}
        for cls in ['fire', 'smoke', 'normal']:
            row = tk.Frame(stats_card, bg=CARD_BG)
            row.pack(fill='x', pady=1)
            tk.Label(row, text=f"dataset/{cls}/", font=self.font_mono,
                     fg=TEXT2, bg=CARD_BG, width=20, anchor='w').pack(side='left')
            v = tk.Label(row, text="? images", font=self.font_mono, fg=TEXT, bg=CARD_BG)
            v.pack(side='left')
            self.ds_stat_labels[cls] = v

        self._refresh_dataset_stats()

        # Progress
        self.data_progress = ttk.Progressbar(t, mode='indeterminate', length=500)
        self.data_progress.pack(pady=(12, 4), padx=20, anchor='w')

        ctrl = tk.Frame(t, bg=BG)
        ctrl.pack(fill='x', padx=20, pady=4)
        self._btn_gen = self._btn(ctrl, "⚡ Generate Sample Data", ACCENT, self._start_data_gen)
        self._btn_gen.pack(side='left')
        self._btn_refresh_ds = self._btn(ctrl, "🔄 Refresh Stats", ACCENT2,
                                          self._refresh_dataset_stats)
        self._btn_refresh_ds.pack(side='left', padx=8)

        # Log box
        tk.Label(t, text="Output Log:", font=self.font_body, fg=TEXT2, bg=BG).pack(anchor='w', padx=20, pady=(10, 2))
        self.data_log = scrolledtext.ScrolledText(t, bg="#111122", fg=TEXT, font=self.font_mono,
                                                  height=12, state='disabled', wrap='word',
                                                  insertbackground=TEXT)
        self.data_log.pack(fill='both', expand=True, padx=20, pady=(0, 12))

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 3 – TRAINING
    # ═══════════════════════════════════════════════════════════════════════════
    def _build_train_tab(self):
        t = self.tab_train
        tk.Label(t, text="🧠 Train the CNN Detection Model",
                 font=self.font_title, fg=TEXT, bg=BG).pack(anchor='w', padx=20, pady=(16, 4))

        info = (f"Architecture: Custom CNN  |  Epochs: {NUM_EPOCHS}  |  "
                f"Batch: {BATCH_SIZE}  |  LR: {LEARNING_RATE}  |  "
                f"Classes: Fire / Smoke / Normal")
        tk.Label(t, text=info, font=self.font_body, fg=TEXT2, bg=BG).pack(anchor='w', padx=20, pady=(0, 10))

        # Requirement check
        req_frame = tk.LabelFrame(t, text="  Requirements  ", font=self.font_body,
                                  fg=TEXT2, bg=CARD_BG, labelanchor='nw', padx=10, pady=8)
        req_frame.pack(fill='x', padx=20, pady=4)
        keras_label = f"Keras / TensorFlow  [{_KERAS_BACKEND}]"
        for name, ok in [(keras_label, TF_OK), ("Pillow (PIL)", PIL_OK), ("scikit-learn", SKLEARN_OK)]:
            row = tk.Frame(req_frame, bg=CARD_BG)
            row.pack(fill='x', pady=1)
            icon = "✅" if ok else "❌"
            color = SUCCESS if ok else DANGER
            tk.Label(row, text=f"{icon} {name}", font=self.font_body,
                     fg=color, bg=CARD_BG).pack(side='left')

        # Epoch progress bar
        self.train_progress_var = tk.DoubleVar(value=0)
        prog_frame = tk.Frame(t, bg=BG)
        prog_frame.pack(fill='x', padx=20, pady=(12, 4))
        tk.Label(prog_frame, text="Training Progress:", font=self.font_body,
                 fg=TEXT2, bg=BG).pack(anchor='w')
        self.train_progress = ttk.Progressbar(prog_frame, variable=self.train_progress_var,
                                               maximum=100, length=700)
        self.train_progress.pack(fill='x', pady=4)
        self.train_pct_label = tk.Label(prog_frame, text="0%", font=self.font_body,
                                        fg=TEXT2, bg=BG)
        self.train_pct_label.pack(anchor='w')

        # Controls
        ctrl = tk.Frame(t, bg=BG)
        ctrl.pack(fill='x', padx=20, pady=4)
        self._btn_train = self._btn(ctrl, "🚀 Start Training", ACCENT, self._start_training)
        self._btn_train.pack(side='left')
        self.train_status_lbl = tk.Label(ctrl, text="", font=self.font_body,
                                          fg=TEXT2, bg=BG)
        self.train_status_lbl.pack(side='left', padx=12)

        # Log
        tk.Label(t, text="Training Log:", font=self.font_body, fg=TEXT2, bg=BG).pack(anchor='w', padx=20, pady=(10, 2))
        self.train_log = scrolledtext.ScrolledText(t, bg="#111122", fg=TEXT, font=self.font_mono,
                                                   height=14, state='disabled', wrap='word',
                                                   insertbackground=TEXT)
        self.train_log.pack(fill='both', expand=True, padx=20, pady=(0, 12))

    # ─── Helpers ──────────────────────────────────────────────────────────────
    def _btn(self, parent, text, color, command, state='normal'):
        return tk.Button(parent, text=text, command=command,
                         bg=color, fg="white", font=self.font_body,
                         relief='flat', padx=14, pady=6, cursor='hand2',
                         activebackground=ACCENT2, activeforeground="white",
                         state=state)

    def _log(self, widget: scrolledtext.ScrolledText, msg: str):
        widget.configure(state='normal')
        widget.insert('end', msg + "\n")
        widget.see('end')
        widget.configure(state='disabled')

    def _refresh_dataset_stats(self):
        cls_folder_map = {'fire': 'fire', 'smoke': 'Smoke', 'normal': 'non fire'}
        for cls, lbl in self.ds_stat_labels.items():
            d = os.path.join(DATASET_DIR, cls_folder_map.get(cls, cls))
            if os.path.isdir(d):
                n = len([f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                color = SUCCESS if n >= 30 else (WARNING if n > 0 else DANGER)
                lbl.configure(text=f"{n} images", fg=color)
            else:
                lbl.configure(text="folder missing", fg=DANGER)

    def _refresh_model_label(self):
        if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1000:
            size_kb = os.path.getsize(MODEL_PATH) / 1024
            self.model_status_lbl.configure(
                text=f"✅ Trained model loaded\n   {MODEL_PATH}\n   Size: {size_kb:.0f} KB",
                fg=SUCCESS)
        else:
            self.model_status_lbl.configure(
                text="⚠️  No trained model found.\n   Using colour-heuristic predictor.\n   Train the model for real accuracy.",
                fg=WARNING)

    def _update_status_bar(self):
        if self.sim_running:
            self.status_bar.configure(
                text=f"  🟢 Simulation running  |  Frames: {self.frame_count}  |  Alerts: {self.alert_count}")
        else:
            self.status_bar.configure(text="  ⚫ Simulation stopped  |  Ready")
        self.after(500, self._update_status_bar)

    # ─── DATA GENERATION ──────────────────────────────────────────────────────
    def _start_data_gen(self):
        self._btn_gen.configure(state='disabled')
        self.data_progress.start(12)
        self._log(self.data_log, "─" * 56)
        self._log(self.data_log, "⚡ Starting sample data generation …")

        def run():
            generate_sample_data(self.log_q)

        threading.Thread(target=run, daemon=True).start()

    # ─── TRAINING ─────────────────────────────────────────────────────────────
    def _start_training(self):
        if not TF_OK:
            messagebox.showerror("Keras / TensorFlow Missing",
                                 "Keras or TensorFlow is required for training.\n"
                                 "Install with:\n  pip install keras\n  -- OR --\n  pip install tensorflow")
            return
        self._btn_train.configure(state='disabled')
        self.train_progress_var.set(0)
        self.train_pct_label.configure(text="0%")
        self.train_status_lbl.configure(text="⏳ Training in progress …", fg=WARNING)
        self._log(self.train_log, "─" * 56)
        self._log(self.train_log, "🚀 Training started …")

        threading.Thread(target=run_training,
                         args=(self.log_q, self.progress_q),
                         daemon=True).start()

    # ─── CCTV SIMULATION ──────────────────────────────────────────────────────
    def _start_sim(self):
        if self.sim_running:
            return
            
        mode = self.sim_mode.get()
        if mode == 1 and not getattr(self, "video_path", ""):
            messagebox.showerror("Error", "Please select a media file first using the 'Select Media' button!")
            return
            
        source = 0 if mode == 0 else self.video_path
        
        if mode == 1 and isinstance(source, str) and source.lower().endswith(('.jpg', '.jpeg', '.png')):
            try:
                img = Image.open(source).convert('RGB')
                self._static_image = np.array(img)[:, :, ::-1] # BGR
                self.cap = None
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image file: {e}")
                return
        else:
            if not CV2_OK:
                messagebox.showerror("Error", "OpenCV (cv2) is required for video/webcam.\nPlease install via terminal: pip install opencv-python")
                return
            self._static_image = None
            self.cap = cv2.VideoCapture(source)
            # Retry once if first open fails (common on some webcam drivers)
            if not self.cap.isOpened():
                self.cap.release()
                time.sleep(0.5)
                self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                tip = "Try a different camera index (e.g. 1)" if source == 0 else "Check the file path is valid."
                messagebox.showerror("Error", f"Failed to open {'webcam' if source == 0 else 'media file'}.\n{tip}")
                return
            
        self.sim_running = True
        self.predictor.reload()
        self._refresh_model_label()
        self._btn_start.configure(state='disabled')
        self._btn_stop.configure(state='normal')
        self.status_dot.configure(text="⬤ LIVE", fg=SUCCESS)
        self.alert_count  = 0
        self.frame_count  = 0
        self._sim_thread_active = True
        threading.Thread(target=self._sim_loop, daemon=True).start()

    def _stop_sim(self):
        self.sim_running = False
        if getattr(self, 'cap', None):
            self.cap.release()
            self.cap = None
        self._btn_start.configure(state='normal')
        self._btn_stop.configure(state='disabled')
        self.status_dot.configure(text="⬤ OFFLINE", fg=TEXT2)
        self.pred_label.configure(text="– – –", fg=TEXT)
        self.alert_badge.configure(text="  ⏹ STOPPED  ", bg=TEXT2)

    def _on_mode_change(self):
        self._target_mode = self.sim_mode.get()
        if self.sim_mode.get() == 1:
            self.btn_pick_vid.pack(side='left', padx=10)
        else:
            self.btn_pick_vid.pack_forget()

    def _sim_loop(self):
        """Background thread: grabs frames from cv2 and posts to main thread."""
        t0_global = time.perf_counter()
        TARGET_FPS = 15  # Process at most 15 fps to keep inference smooth
        frame_interval = 1.0 / TARGET_FPS
        skip_every = 2   # Skip every N frames to reduce inference load
        raw_frame_count = 0

        while self.sim_running and (
            (getattr(self, 'cap', None) is not None and self.cap.isOpened())
            or getattr(self, '_static_image', None) is not None
        ):
            t0 = time.perf_counter()

            if getattr(self, '_static_image', None) is not None:
                frame_bgr = self._static_image.copy()
            else:
                ret, frame_bgr = self.cap.read()
                if not ret:
                    if self.sim_mode.get() == 1:  # video file — stop at end
                        break
                    else:  # webcam — retry once
                        time.sleep(0.05)
                        continue

            raw_frame_count += 1
            # Skip frames to reduce inference load
            if raw_frame_count % skip_every != 0:
                continue

            try:
                frame_rgb = frame_bgr[:, :, ::-1]
                probs = self.predictor.predict(frame_rgb)
            except Exception:
                continue

            self.frame_count += 1
            el = time.perf_counter() - t0_global
            current_fps = self.frame_count / el if el > 0 else 0

            self.after(0, self._update_sim_ui, frame_rgb, probs, current_fps)

            # FPS limiter
            elapsed = time.perf_counter() - t0
            sleep_t = max(0, frame_interval - elapsed)
            time.sleep(sleep_t)

        self.after(0, self._stop_sim)

    def _update_sim_ui(self, frame_rgb: np.ndarray, probs: np.ndarray, current_fps: float):
        """Called from main thread to update all UI elements."""
        w = self.cam_canvas.winfo_width()
        h = self.cam_canvas.winfo_height()
        if w < 10 or h < 10:
            return

        # ── process_frame API: status/alert only, no probabilities exposed ────
        result     = process_frame(probs, frame_rgb)
        fire_ratio = result["fire_ratio"]
        overlay    = result["overlay"]

        # ── Frame consistency: require N consecutive frames before alerting ──
        raw_status = result["status"]
        if raw_status == "fire":
            self._fire_streak  += 1
            self._smoke_streak  = 0
        elif raw_status == "smoke":
            self._smoke_streak += 1
            self._fire_streak   = 0
        else:
            self._fire_streak   = 0
            self._smoke_streak  = 0

        # Override status based on streak
        if self._fire_streak >= self._STREAK_NEEDED:
            status   = "fire"
            is_alert = True
            risk     = result["risk"]
            alert_msg = result["alertMsg"]
        elif self._smoke_streak >= self._STREAK_NEEDED:
            status   = "smoke"
            is_alert = True
            risk     = result["risk"]
            alert_msg = result["alertMsg"]
        else:
            status   = "normal"   # not enough consecutive frames yet
            is_alert = False
            risk     = "NONE"
            alert_msg = "NORMAL"

        alert_type = result["alertType"]

        STATUS_DISPLAY = {
            "fire":    ("FIRE - HIGH RISK", "#FF3B30"),
            "smoke":   ("SMOKE DETECTED",   "#8E8E93"),
            "normal":  ("Normal",            "#34C759"),
            "unknown": ("Unknown",           "#FF9F0A"),
        }

        label_text, color_hex = STATUS_DISPLAY[status]
        c = tuple(int(color_hex.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))

        # Show original frame always — only add colored border/badge overlay, NOT replace frame
        display_frame = frame_rgb

        # ── Draw frame on canvas ──────────────────────────────────────────────
        pil_img = Image.fromarray(display_frame).resize((w, h), Image.LANCZOS)
        draw    = ImageDraw.Draw(pil_img)

        # Timestamp bar
        ts = time.strftime("%Y-%m-%d  %H:%M:%S")
        draw.rectangle([(0, h - 26), (w, h)], fill=(0, 0, 0, 160))
        draw.text((8, h - 20), f"CAM-01  {ts}  |  Frame #{self.frame_count}", fill=(200, 200, 200))

        # Status badge + fire area %
        badge_label = label_text
        if fire_ratio > 0:
            badge_label += f"  Fire:{fire_ratio*100:.0f}%"
        draw.rectangle([(0, 0), (320, 38)], fill=(*c, 220))
        draw.text((8, 8), badge_label, fill=(255, 255, 255))

        # Alert border + text (blink)
        if is_alert:
            blink = int(time.time() * 3) % 2 == 0
            border_color = (255, 50, 50) if risk == "HIGH" else (255, 160, 10)
            if blink:
                draw.rectangle([(0, 0), (w - 1, h - 1)], outline=border_color, width=5)
                draw.text((w // 2 - 100, 50), alert_msg, fill=border_color)

        tk_img = ImageTk.PhotoImage(pil_img)
        self.cam_canvas.delete("all")
        self.cam_canvas.create_image(0, 0, anchor='nw', image=tk_img)
        self.cam_canvas._img_ref = tk_img

        # ── Prediction label (no probability) ────────────────────────────────
        self.pred_label.configure(text=label_text, fg=color_hex)

        # ── Alert badge ───────────────────────────────────────────────────────
        if is_alert:
            self.alert_count += 1
            badge_bg = DANGER if risk == "HIGH" else WARNING
            self.alert_badge.configure(text=f"  {alert_msg}  ", bg=badge_bg)
            beep_freq = 1200 if risk == "HIGH" else 800
            beep_dur  = 500  if risk == "HIGH" else 300
            threading.Thread(
                target=lambda f=beep_freq, d=beep_dur: __import__('winsound').Beep(f, d),
                daemon=True).start()
        elif status == "unknown":
            self.alert_badge.configure(text="  UNKNOWN - MONITORING  ", bg=WARNING)
        else:
            self.alert_badge.configure(text="  NORMAL  ", bg=SUCCESS)

        # ── Stats ─────────────────────────────────────────────────────────────
        self.stat_frames_lbl.configure(text=str(self.frame_count))
        self.stat_alerts_lbl.configure(text=str(self.alert_count))
        self.stat_fps_lbl.configure(text=f"{current_fps:.1f}")
        latency = getattr(self.predictor, 'last_latency_ms', 0)
        self.stat_latency_lbl.configure(text=f"{latency:.1f}")

    # ─── QUEUE POLLING ────────────────────────────────────────────────────────
    def _poll_queues(self):
        # Data / training logs from background threads
        while not self.log_q.empty():
            msg = self.log_q.get_nowait()
            if msg == "DONE_DATA":
                self.data_progress.stop()
                self._btn_gen.configure(state='normal')
                self._log(self.data_log, "\n✅ Sample data generation complete!")
                self._refresh_dataset_stats()
            elif msg == "DONE_TRAIN_OK":
                self.train_status_lbl.configure(text="✅ Training complete!", fg=SUCCESS)
                self._btn_train.configure(state='normal')
                self.predictor.reload()
                self._refresh_model_label()
            elif msg == "DONE_TRAIN_FAIL":
                self.train_status_lbl.configure(text="❌ Training failed – see log", fg=DANGER)
                self._btn_train.configure(state='normal')
            else:
                # Route to whichever log is visible
                if "epoch" in msg.lower() or "train" in msg.lower() or "load" in msg.lower() \
                        or "split" in msg.lower() or "param" in msg.lower() or "model" in msg.lower() \
                        or "💾" in msg or "🧠" in msg or "🚀" in msg or "🔍" in msg:
                    self._log(self.train_log, msg)
                else:
                    self._log(self.data_log, msg)

        while not self.progress_q.empty():
            kind, pct = self.progress_q.get_nowait()
            if kind == "training":
                self.train_progress_var.set(pct)
                self.train_pct_label.configure(text=f"{pct}%")

        self.after(150, self._poll_queues)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not PIL_OK:
        print("[ERROR] Pillow is required. Install with:  pip install Pillow")
        sys.exit(1)

    app = FireDetectionApp()
    app.mainloop()
