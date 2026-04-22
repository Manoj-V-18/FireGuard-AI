"""Utility functions for Fire & Smoke Detection System"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from pathlib import Path
import os

def load_and_preprocess_image(image_path, img_size=128):
    """
    Load and preprocess an image for model input.
    
    Args:
        image_path: Path to the image file
        img_size: Size to resize image to (default: 128)
    
    Returns:
        Preprocessed image as numpy array
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize
        img = cv2.resize(img, (img_size, img_size))
        
        # Normalize to 0-1 range
        img = img.astype('float32') / 255.0
        
        return img
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None

def preprocess_frame(frame, img_size=128):
    """
    Preprocess a video frame for model prediction.
    
    Args:
        frame: Input frame from video/camera
        img_size: Size to resize frame to
    
    Returns:
        Preprocessed frame
    """
    # Resize
    frame_resized = cv2.resize(frame, (img_size, img_size))
    
    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    
    # Normalize
    frame_normalized = frame_rgb.astype('float32') / 255.0
    
    # Add batch dimension
    frame_batch = np.expand_dims(frame_normalized, axis=0)
    
    return frame_batch

def get_class_distribution(dataset_dir):
    """
    Get the distribution of classes in dataset.
    
    Args:
        dataset_dir: Path to dataset directory
    
    Returns:
        Dictionary with class counts
    """
    classes = {}
    for class_name in os.listdir(dataset_dir):
        class_path = os.path.join(dataset_dir, class_name)
        if os.path.isdir(class_path):
            classes[class_name] = len(os.listdir(class_path))
    return classes

def plot_training_history(history):
    """
    Plot training and validation accuracy/loss.
    
    Args:
        history: Training history from model.fit()
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss plot
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_labels):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_labels: Dictionary of class label names
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[class_labels.get(i, str(i)) for i in range(len(class_labels))],
                yticklabels=[class_labels.get(i, str(i)) for i in range(len(class_labels))])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()

def display_detection_result(frame, prediction, class_labels, confidence_threshold=0.7):
    """
    Display detection result on frame with label and confidence.
    
    Args:
        frame: Input frame
        prediction: Model prediction probabilities
        class_labels: Dictionary of class label names
        confidence_threshold: Minimum confidence for alert
    
    Returns:
        Annotated frame
    """
    predicted_class = np.argmax(prediction)
    confidence = prediction[predicted_class]
    
    label = class_labels.get(predicted_class, "Unknown")
    
    # Color based on detection (fire=0, normal=1, smoke=2)
    if predicted_class == 0:  # Fire
        color = (0, 0, 255)  # Red
        alert = confidence > confidence_threshold
    elif predicted_class == 2:  # Smoke
        color = (128, 128, 0)  # Blue-Green
        alert = confidence > confidence_threshold
    else:  # Normal
        color = (0, 255, 0)  # Green
        alert = False
    
    # Add background rectangle for text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    thickness = 2
    
    text = f"{label} - {confidence:.2%}"
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    
    x, y = 10, 30
    cv2.rectangle(frame, (x, y - text_size[1] - 10), 
                  (x + text_size[0] + 10, y + 10), color, -1)
    cv2.putText(frame, text, (x + 5, y), font, font_scale, (255, 255, 255), thickness)
    
    # Add alert indicator if needed
    if alert:
        cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, frame.shape[0]-1), (0, 0, 255), 3)
        cv2.putText(frame, "⚠ ALERT", (frame.shape[1]//2 - 100, 80), 
                   font, 2, (0, 0, 255), 3)
    
    return frame, alert

def load_training_data(dataset_dir, img_size=128):
    """
    Load all training data from dataset directory.
    
    Args:
        dataset_dir: Path to dataset directory
        img_size: Size to resize images to
    
    Returns:
        Tuple of (X, y) where X is data and y is labels
    """
    images = []
    labels = []
    
    class_names = sorted(os.listdir(dataset_dir))
    
    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        
        print(f"Loading {class_name} images...")
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            img = load_and_preprocess_image(img_path, img_size)
            
            if img is not None:
                images.append(img)
                labels.append(class_idx)
    
    return np.array(images), np.array(labels), class_names
