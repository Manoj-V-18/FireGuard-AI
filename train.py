"""
Fire & Smoke Detection - Model Training Script
Trains a MobileNetV2 transfer learning model with class weights and fine-tuning
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

import config
from utils import (load_training_data, plot_training_history,
                   plot_confusion_matrix, get_class_distribution)

np.random.seed(42)
tf.random.set_seed(42)


# ── 3) MODELING: MobileNetV2 Transfer Learning (recommended over plain CNN) ──
def build_transfer_learning_model(input_shape=(config.IMG_SIZE, config.IMG_SIZE, config.IMG_CHANNELS),
                                  num_classes=config.NUM_CLASSES):
    """
    MobileNetV2 transfer learning model.
    Phase 1: Train only top layers (base frozen)
    Phase 2: Fine-tune last 30 layers of base
    """
    base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = False  # Phase 1: freeze base

    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs)


def build_cnn_model(input_shape=(config.IMG_SIZE, config.IMG_SIZE, config.IMG_CHANNELS),
                    num_classes=config.NUM_CLASSES):
    """Lightweight CNN fallback."""
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(), layers.MaxPooling2D(), layers.Dropout(0.25),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(), layers.MaxPooling2D(), layers.Dropout(0.25),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(), layers.MaxPooling2D(), layers.Dropout(0.25),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(), layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.5),
        layers.Dense(256, activation='relu'), layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])


# ── 4) PREPROCESSING & AUGMENTATION ─────────────────────────────────────────
def get_augmentation():
    """
    Augmentation strategy:
    - Flips/rotations: handle different camera angles
    - Brightness/contrast: handle day/night CCTV conditions
    - Zoom/shift: handle fire at different distances
    - NO channel shuffle (would destroy fire color signal)
    """
    return ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],   # CCTV lighting variation
        fill_mode='nearest'
    )


def train_model(model, X_train, y_train, X_val, y_val,
                class_weights=None, epochs=config.NUM_EPOCHS, phase=1):
    """
    Train with callbacks:
    - EarlyStopping: stop if val_loss doesn't improve
    - ReduceLROnPlateau: lower LR when stuck
    - ModelCheckpoint: save best model only
    """
    lr = config.LEARNING_RATE if phase == 1 else config.LEARNING_RATE * 0.1
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        ModelCheckpoint(
            os.path.join(config.MODEL_DIR, 'best_model.h5'),
            monitor='val_accuracy', save_best_only=True, verbose=1
        )
    ]

    datagen = get_augmentation()
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=config.BATCH_SIZE),
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        class_weight=class_weights,
        steps_per_epoch=max(1, len(X_train) // config.BATCH_SIZE),
        verbose=1
    )
    return history


# ── 5) EVALUATION & THRESHOLDS ───────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, class_names):
    """
    Threshold strategy:
    - Fire recall target: >= 0.90 (never miss a fire)
    - Smoke recall target: >= 0.85
    - Normal precision target: >= 0.80 (limit false alarms)
    """
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    print(f"\n✅ Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    # Labels match alphabetical training order: fire=0, normal=1, smoke=2
    label_names = ['fire', 'normal', 'smoke']
    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=label_names))

    # Per-class probability analysis for threshold tuning
    print("\n🎯 Threshold Analysis (fire & smoke detection):")
    for cls_idx, cls_name in enumerate(label_names):
        cls_mask = y_true == cls_idx
        if cls_mask.sum() == 0:
            continue
        avg_conf = y_pred_probs[cls_mask, cls_idx].mean()
        print(f"  {cls_name:8s} avg confidence when true: {avg_conf:.3f}")

    plot_confusion_matrix(y_true, y_pred, {0: 'fire', 1: 'normal', 2: 'smoke'})


def main():
    print("🔥 Fire & Smoke Detection - Training Pipeline")
    print("=" * 50)

    if not os.path.exists(config.DATASET_DIR):
        print(f"❌ Dataset not found at {config.DATASET_DIR}")
        return

    # ── 2) DATA HANDLING ─────────────────────────────────────────────────────
    print("\n📊 Dataset Statistics:")
    class_dist = get_class_distribution(config.DATASET_DIR)
    total = 0
    for class_name, count in sorted(class_dist.items()):
        print(f"  {class_name}: {count} images")
        total += count

    if total < 90:
        print("\n⚠️  WARNING: Very small dataset (<90 images total).")
        print("   Recommended: 500+ images per class for reliable detection.")
        print("   Add more images to dataset/fire/, dataset/smoke/, dataset/normal/")

    print("\n📂 Loading training data...")
    # load_training_data uses sorted() → alphabetical: fire=0, normal=1, smoke=2
    X, y, class_names = load_training_data(config.DATASET_DIR, config.IMG_SIZE)

    if len(X) == 0:
        print("❌ No images found.")
        return

    print(f"✅ Loaded {len(X)} images | Classes (sorted): {class_names}")
    print(f"   Class mapping: {dict(enumerate(class_names))}")

    # One-hot encode
    y_encoded = keras.utils.to_categorical(y, config.NUM_CLASSES)

    # ── 3) IMBALANCED CLASS HANDLING ─────────────────────────────────────────
    class_weights_array = compute_class_weight('balanced', classes=np.unique(y), y=y)
    class_weights = dict(enumerate(class_weights_array))
    print(f"\n⚖️  Class weights (imbalance correction): {class_weights}")

    # Train/Val/Test split: 70/15/15
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.15, random_state=42,
        stratify=np.argmax(y_encoded, axis=1)
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42,
        stratify=np.argmax(y_train, axis=1)
    )
    print(f"\n🔀 Split → Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # ── MODEL SELECTION ───────────────────────────────────────────────────────
    print("\n🧠 Building model...")
    use_tl = input("Use Transfer Learning MobileNetV2? (recommended) (y/n): ").lower() == 'y'
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    if use_tl:
        model = build_transfer_learning_model()
        print("✅ MobileNetV2 Transfer Learning model built")

        # Phase 1: Train top layers only
        print("\n🚀 Phase 1: Training top layers (base frozen)...")
        history1 = train_model(model, X_train, y_train, X_val, y_val,
                               class_weights=class_weights, epochs=15, phase=1)
        plot_training_history(history1)

        # Phase 2: Fine-tune last 30 layers of MobileNetV2
        print("\n🔧 Phase 2: Fine-tuning last 30 layers of MobileNetV2...")
        base_model = model.layers[1]  # MobileNetV2 is second layer in functional model
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        trainable_count = sum(1 for l in base_model.layers if l.trainable)
        print(f"   Unfrozen {trainable_count} layers for fine-tuning")

        history2 = train_model(model, X_train, y_train, X_val, y_val,
                               class_weights=class_weights, epochs=10, phase=2)
        plot_training_history(history2)
    else:
        model = build_cnn_model()
        print("✅ CNN model built")
        history = train_model(model, X_train, y_train, X_val, y_val,
                              class_weights=class_weights, epochs=config.NUM_EPOCHS)
        plot_training_history(history)

    # ── 5) EVALUATE ───────────────────────────────────────────────────────────
    print("\n🔍 Evaluating on test set...")
    evaluate_model(model, X_test, y_test, class_names)

    # ── SAVE FINAL MODEL ──────────────────────────────────────────────────────
    model_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
    model.save(model_path)
    print(f"\n💾 Model saved → {model_path}")
    print("\n✅ Training complete! Run 'python detect.py' to test detection.")


if __name__ == "__main__":
    main()
