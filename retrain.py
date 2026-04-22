"""
Retrain fire_smoke_model.h5 on the real dataset images.
Run: python retrain.py
"""
import os, sys, logging, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")
logging.getLogger("absl").setLevel(logging.ERROR)

import numpy as np
from PIL import Image
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET_DIR = "dataset"
MODEL_PATH  = "models/fire_smoke_model.h5"
IMG_SIZE    = 128
BATCH_SIZE  = 8
EPOCHS      = 30
LR          = 0.0005
CLASS_MAP   = {"fire": 0, "smoke": 1, "normal": 2}

# ── Load images ───────────────────────────────────────────────────────────────
print("Loading dataset...")
X, y = [], []
for cls_name, cls_idx in CLASS_MAP.items():
    cls_dir = os.path.join(DATASET_DIR, cls_name)
    files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    for f in files:
        try:
            img = Image.open(os.path.join(cls_dir, f)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            X.append(np.array(img, dtype=np.float32) / 255.0)
            y.append(cls_idx)
        except Exception as e:
            print(f"  Skip {f}: {e}")
    print(f"  {cls_name}: {len(files)} images")

X = np.array(X, dtype=np.float32)
y_cat = np.eye(3, dtype=np.float32)[np.array(y)]
print(f"Total: {len(X)} images\n")

# ── Augmentation (critical with small dataset) ────────────────────────────────
aug = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    validation_split=0.2
)

train_gen = aug.flow(X, y_cat, batch_size=BATCH_SIZE, subset="training",  seed=42)
val_gen   = aug.flow(X, y_cat, batch_size=BATCH_SIZE, subset="validation", seed=42)

# ── MobileNetV2 transfer learning (best for small datasets) ──────────────────
print("Building MobileNetV2 transfer learning model...")
base = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base.trainable = False  # freeze base first

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(3, activation="softmax")
])
model.compile(optimizer=Adam(LR), loss="categorical_crossentropy", metrics=["accuracy"])

# ── Phase 1: train top layers ─────────────────────────────────────────────────
print(f"Phase 1: Training top layers for {EPOCHS} epochs...")
cb = keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, verbose=1)
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=[cb], verbose=1)

# ── Phase 2: fine-tune last 30 layers ────────────────────────────────────────
print("\nPhase 2: Fine-tuning last 30 layers...")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=Adam(LR / 10), loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_gen, validation_data=val_gen, epochs=20,
          callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, verbose=1)],
          verbose=1)

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
model.save(MODEL_PATH)
print(f"\nModel saved to {MODEL_PATH}")
print("Now run: python app_gui.py")
