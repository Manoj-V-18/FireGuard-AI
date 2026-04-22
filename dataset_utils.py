"""
Dataset Preparation Guide
Instructions for preparing the Fire & Smoke Detection dataset
"""

import os
import shutil
import cv2
import numpy as np
from pathlib import Path

def create_sample_data():
    """
    Create sample synthetic data for testing purposes.
    This generates simple colored images to test the pipeline.
    """
    print("🔧 Creating sample synthetic dataset for testing...")
    
    dataset_dir = "dataset"
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Create sample classes
    classes = {
        'fire': [(0, 50, 200), (0, 100, 255), (100, 150, 255)],  # Red/Orange tones
        'smoke': [(150, 150, 150), (200, 200, 200), (100, 100, 100)],  # Gray tones
        'normal': [(100, 200, 100), (150, 220, 150), (50, 150, 50)]  # Green tones
    }
    
    images_per_class = 100  # Create 100 images per class for quick testing
    
    for class_name, colors in classes.items():
        class_dir = os.path.join(dataset_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        print(f"  Creating {images_per_class} {class_name} images...")
        
        for i in range(images_per_class):
            # Generate random image with dominant color from the class
            img = np.random.randint(50, 200, (128, 128, 3), dtype=np.uint8)
            
            # Add some color variation
            color = colors[i % len(colors)]
            img[:, :] = np.array(color, dtype=np.uint8)
            
            # Add some random noise
            noise = np.random.randint(-20, 20, (128, 128, 3), dtype=np.int16)
            img = np.clip(img + noise, 0, 255).astype(np.uint8)
            
            # Save image
            filename = os.path.join(class_dir, f"{class_name}_{i:03d}.jpg")
            cv2.imwrite(filename, img)
        
        print(f"    ✅ Created {images_per_class} {class_name} images")
    
    print("\n✅ Sample dataset created!")
    print("   Location: dataset/")
    print("   Created: 100 fire, 100 smoke, 100 normal images")
    print("\n📌 Note: For production, use real fire and smoke images!")

def get_dataset_statistics():
    """Print dataset statistics"""
    dataset_dir = "dataset"
    
    if not os.path.exists(dataset_dir):
        print("❌ Dataset directory not found")
        return
    
    print("\n📊 Dataset Statistics:")
    print("-" * 40)
    
    total_images = 0
    for class_name in sorted(os.listdir(dataset_dir)):
        class_path = os.path.join(dataset_dir, class_name)
        if os.path.isdir(class_path):
            count = len(os.listdir(class_path))
            total_images += count
            print(f"  {class_name:10} : {count:4} images")
    
    print("-" * 40)
    print(f"  {'Total':10} : {total_images:4} images")

def organize_images(source_dir, target_dataset_dir="dataset"):
    """
    Organize raw images into train/val/test splits.
    
    Args:
        source_dir: Directory containing subdirectories of each class
        target_dataset_dir: Target dataset directory
    """
    print(f"📂 Organizing images from {source_dir}...")
    
    os.makedirs(target_dataset_dir, exist_ok=True)
    
    for class_name in os.listdir(source_dir):
        source_class_dir = os.path.join(source_dir, class_name)
        target_class_dir = os.path.join(target_dataset_dir, class_name)
        
        if not os.path.isdir(source_class_dir):
            continue
        
        os.makedirs(target_class_dir, exist_ok=True)
        
        # Copy images
        image_files = [f for f in os.listdir(source_class_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        print(f"  {class_name}: copying {len(image_files)} images...")
        
        for img_file in image_files:
            src = os.path.join(source_class_dir, img_file)
            dst = os.path.join(target_class_dir, img_file)
            shutil.copy2(src, dst)
        
        print(f"    ✅ {len(image_files)} images copied")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "create_sample":
            create_sample_data()
        elif sys.argv[1] == "stats":
            get_dataset_statistics()
        elif sys.argv[1] == "organize":
            if len(sys.argv) > 2:
                organize_images(sys.argv[2])
            else:
                print("Usage: python dataset_utils.py organize <source_directory>")
    else:
        print("🔧 Fire & Smoke Detection - Dataset Utilities")
        print("=" * 50)
        print("\nUsage:")
        print("  1. Create sample dataset:")
        print("     python dataset_utils.py create_sample")
        print("\n  2. View dataset statistics:")
        print("     python dataset_utils.py stats")
        print("\n  3. Organize images into dataset folder:")
        print("     python dataset_utils.py organize <source_dir>")
