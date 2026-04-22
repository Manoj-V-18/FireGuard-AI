#!/usr/bin/env python3
"""
Lightweight sample data generator WITHOUT cv2 dependency
Uses PIL and NumPy instead
"""

import os
import sys
import numpy as np
from PIL import Image

def create_sample_data_lite():
    """Create sample dataset using PIL (no cv2 needed)"""
    
    print("=" * 60)
    print("🔥 Fire & Smoke Detection - Lite Data Generator")
    print("=" * 60)
    
    dataset_dir = "dataset"
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Define class colors
    classes = {
        'fire': (200, 100, 50),      # Orange tones
        'smoke': (150, 150, 150),     # Gray tones  
        'normal': (100, 200, 100)     # Green tones
    }
    
    images_per_class = 50
    img_size = (128, 128)
    
    print(f"\n📝 Creating sample dataset ({images_per_class} images per class)...\n")
    
    for class_name, base_color in classes.items():
        class_dir = os.path.join(dataset_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        for i in range(images_per_class):
            # Create random image with base color
            img_array = np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8)
            
            # Set base color
            img_array[:, :] = list(base_color)
            
            # Add random noise for variation
            noise = np.random.randint(-40, 40, img_array.shape, dtype=np.int16)
            img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            # Convert to PIL Image and save
            img = Image.fromarray(img_array, 'RGB')
            filename = os.path.join(class_dir, f"{class_name}_{i:03d}.jpg")
            img.save(filename, quality=85)
        
        count = len(os.listdir(class_dir))
        print(f"  ✅ {class_name:10} - {count:2} images created")
    
    # Verify creation
    print(f"\n" + "=" * 60)
    total_images = 0
    for class_name in classes.keys():
        class_dir = os.path.join(dataset_dir, class_name)
        count = len(os.listdir(class_dir))
        total_images += count
    
    print(f"✅ Dataset ready! Total: {total_images} images")
    print(f"   Location: {os.path.abspath(dataset_dir)}")
    print(f"\n🎉 Ready to train! Run: python train.py")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    try:
        create_sample_data_lite()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
