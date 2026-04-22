"""Configuration settings for Fire & Smoke Detection System"""

# Dataset Configuration
DATASET_DIR = "FOREST_FIRE_SMOKE_AND_NON_FIRE_DATASET/train"
FIRE_DIR = "FOREST_FIRE_SMOKE_AND_NON_FIRE_DATASET/train/fire"
SMOKE_DIR = "FOREST_FIRE_SMOKE_AND_NON_FIRE_DATASET/train/Smoke"
NORMAL_DIR = "FOREST_FIRE_SMOKE_AND_NON_FIRE_DATASET/train/non fire"

# Image Configuration
IMG_SIZE = 128
IMG_CHANNELS = 3
BATCH_SIZE = 32

# Model Configuration
MODEL_NAME = "fire_smoke_model.h5"
MODEL_DIR = "models"
NUM_CLASSES = 3  # Fire, Smoke, Normal
NUM_EPOCHS = 20
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# Class Labels (sorted alphabetical order: fire=0, non fire=1, Smoke=2)
CLASS_LABELS = {
    0: "🔥 Fire",
    1: "✅ Normal",
    2: "🌫 Smoke"
}

# Detection Configuration
CONFIDENCE_THRESHOLD = 0.7
ALERT_THRESHOLD = 0.8

# Camera/Video Configuration
CAMERA_INDEX = 0
FRAME_RATE = 30
DISPLAY_WIDTH = 800
DISPLAY_HEIGHT = 600

# Alert Configuration
ENABLE_AUDIO_ALERT = True
ALERT_SOUND_FILE = "alert.wav"
