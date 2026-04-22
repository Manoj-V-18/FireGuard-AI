#!/usr/bin/env python3
"""
Simplified test - check Python and run sample data generation
"""

import os
import sys

print("=" * 60)
print("🔥 Fire & Smoke Detection - Setup Test")
print("=" * 60)

print(f"\n✅ Python Version: {sys.version}")
print(f"📍 Working Directory: {os.getcwd()}")

# Try importing key libraries
libraries = {
    'cv2': 'OpenCV',
    'numpy': 'NumPy', 
    'tensorflow': 'TensorFlow',
    'matplotlib': 'Matplotlib',
    'sklearn': 'scikit-learn'
}

print("\n📦 Checking Libraries:")
available = []
missing = []

for lib, name in libraries.items():
    try:
        mod = __import__(lib)
        version = getattr(mod, '__version__', 'unknown')
        print(f"  ✅ {name:15} {version}")
        available.append(lib)
    except ImportError:
        print(f"  ❌ {name:15} NOT INSTALLED")
        missing.append(name)

# Try to generate sample data
print("\n" + "=" * 60)
if 'cv2' in available and 'numpy' in available:
    print("📝 Generating Sample Dataset...")
    try:
        import cv2
        import numpy as np
        from pathlib import Path
        
        dataset_dir = "dataset"
        os.makedirs(dataset_dir, exist_ok=True)
        
        # Create sample classes
        classes = {
            'fire': [200, 100, 50],      # Orange tones
            'smoke': [150, 150, 150],     # Gray tones  
            'normal': [100, 200, 100]     # Green tones
        }
        
        images_per_class = 50
        
        for class_name, color in classes.items():
            class_dir = os.path.join(dataset_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            for i in range(images_per_class):
                # Create image with class color
                img = np.full((128, 128, 3), color, dtype=np.uint8)
                
                # Add noise
                noise = np.random.randint(-30, 30, (128, 128, 3), dtype=np.int16)
                img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                
                filename = os.path.join(class_dir, f"{class_name}_{i:03d}.jpg")
                cv2.imwrite(filename, img)
            
            print(f"  ✅ Created {images_per_class} {class_name} images")
        
        print(f"\n✅ Sample dataset created in '{dataset_dir}/'")
        print("   Fire: 50 images")
        print("   Smoke: 50 images")
        print("   Normal: 50 images")
        print("\n🎉 Ready to train! Run: python train.py")
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
else:
    print("❌ NumPy or OpenCV not available - cannot generate sample data")
    print("\n📝 install dependencies first:")
    print("   pip install -r requirements.txt")

print("\n" + "=" * 60)
