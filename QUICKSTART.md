"""
Quick Start Guide for Fire & Smoke Detection Project
Get up and running in minutes!
"""

# ============================================================================
# 🚀 QUICK START GUIDE - Fire & Smoke Detection
# ============================================================================

# STEP 1: Install Dependencies
# ============================================================================
"""
Open your terminal/PowerShell and run:

Windows (PowerShell):
    python -m pip install --upgrade pip
    pip install -r requirements.txt

Linux/Mac:
    python3 -m pip install --upgrade pip
    pip3 install -r requirements.txt

✅ This will install:
   - TensorFlow & Keras (Deep Learning)
   - OpenCV (Computer Vision)
   - NumPy, Matplotlib (Data Processing & Visualization)
   - scikit-learn (ML Utilities)
"""

# STEP 2: Prepare Dataset
# ============================================================================
"""
Option A: Create Sample Dataset (for testing)
   python dataset_utils.py create_sample
   
   This creates 100 sample images each for fire, smoke, and normal.
   WARNING: This is for testing only! Use real images for production.

Option B: Add Your Own Images
   1. Go to the 'dataset' folder
   2. Create subdirectories: fire/, smoke/, normal/
   3. Add your images:
      
      dataset/
      ├── fire/
      │   ├── fire_001.jpg
      │   ├── fire_002.jpg
      │   └── ...
      ├── smoke/
      │   ├── smoke_001.jpg
      │   ├── smoke_002.jpg
      │   └── ...
      └── normal/
          ├── normal_001.jpg
          ├── normal_002.jpg
          └── ...
   
   Recommended: At least 100-200 images per class for good results!

Option C: Use Dataset Organizer
   If you have images in a folder structure, use:
   python dataset_utils.py organize <your_folder>
"""

# STEP 3: Train the Model
# ============================================================================
"""
Run the training script:
   
   python train.py

When prompted, choose:
   Use Transfer Learning (MobileNetV2)? (y/n): 
   
   - 'y' for Transfer Learning (Recommended - faster, better)
   - 'n' for Custom CNN (More control)

✅ This will:
   1. Load and preprocess your images
   2. Split into train/validation/test sets
   3. Train the model (2-5 minutes with sample data, more with large datasets)
   4. Evaluate performance
   5. Save the model to models/fire_smoke_model.h5
   6. Generate visualizations (training_history.png, confusion_matrix.png)
"""

# STEP 4: Test with Real-Time Detection
# ============================================================================
"""
Option A: Webcam Detection (Interactive mode)
   python detect.py
   
   Select option 1 for webcam
   
   Controls:
   - 'q' : Quit
   - 's' : Save current frame
   - 'r' : Reset alert

Option B: Webcam Detection (Direct)
   python detect.py --mode webcam

Option C: Video File Detection
   python detect.py --mode video --source path/to/video.mp4
   
   Save output? Add --save flag

Option D: Image Detection
   python detect.py --mode image --source path/to/image.jpg

Advanced Options:
   --camera 0              # Specify camera index (default: 0)
   --model custom/path.h5  # Use custom model
   --save                  # Save output video
   --no-display            # Run without display
"""

# STEP 5: Monitor Performance
# ============================================================================
"""
After training, check:
   1. training_history.png - Training curves (accuracy/loss)
   2. confusion_matrix.png - Classification performance
   3. Console output - Accuracy, Precision, Recall, F1-Score

Good Results:
   - Accuracy > 85%
   - Balanced Precision/Recall for each class
   - Minimal false positives in normal scenes
"""

# ============================================================================
# 📊 FILE STRUCTURE
# ============================================================================
"""
fire-smoke-detection/
│
├── 📂 dataset/              ← Add your images here!
│   ├── fire/               ← Fire images
│   ├── smoke/              ← Smoke images
│   └── normal/             ← Normal scene images
│
├── 📂 models/              ← Trained models saved here
│   └── fire_smoke_model.h5 ← Generated after training
│
├── 🐍 train.py             ← Training script
├── 🐍 detect.py            ← Detection script
├── 🐍 config.py            ← Configuration settings
├── 🐍 utils.py             ← Utility functions
├── 🐍 dataset_utils.py     ← Dataset tools
├── 📄 requirements.txt      ← Dependencies
├── 📄 README.md            ← Full documentation
└── 🔍 .gitignore           ← Git ignore file
"""

# ============================================================================
# ⚙️ CONFIGURATION
# ============================================================================
"""
Edit config.py to customize:

Image properties:
   IMG_SIZE = 128          # Resize images to 128×128
   BATCH_SIZE = 32         # Training batch size

Model properties:
   NUM_EPOCHS = 20         # Training epochs
   LEARNING_RATE = 0.001   # Learning rate for Adam optimizer

Detection properties:
   CONFIDENCE_THRESHOLD = 0.7   # Alert confidence threshold
   ALERT_THRESHOLD = 0.8        # High confidence alert

Camera properties:
   CAMERA_INDEX = 0        # Default camera
   FRAME_RATE = 30         # FPS
"""

# ============================================================================
# 🔧 TROUBLESHOOTING
# ============================================================================
"""
Problem: "No module named 'tensorflow'"
Solution: pip install tensorflow==2.14.0

Problem: "OpenCV not found"
Solution: pip install opencv-python==4.8.1.78

Problem: "CUDA/GPU not detected"
Solution: CPU mode will be used automatically (slower but works)
         To use GPU: pip install tensorflow[and-cuda]

Problem: "Dataset not found" during training
Solution: Add images to dataset/fire/, dataset/smoke/, dataset/normal/
         Or create sample data: python dataset_utils.py create_sample

Problem: "Model not found" during detection
Solution: Run training first: python train.py
         Or specify model path: python detect.py --model path/to/model.h5

Problem: Webcam not working
Solution: 
   1. Check camera is connected
   2. Try different camera index: python detect.py --camera 1
   3. Test with: python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"
"""

# ============================================================================
# 🎓 LEARNING PATH
# ============================================================================
"""
1. 📚 Understand the concepts:
   - Read README.md for full documentation
   - Review config.py to understand settings
   - Check utils.py for helper functions

2. 🧪 Test with sample data:
   - python dataset_utils.py create_sample
   - python train.py (select transfer learning for speed)
   - python detect.py

3. 📊 Use your own data:
   - Add fire, smoke, normal images to dataset folders
   - Retrain: python train.py
   - Test: python detect.py --mode image --source test_image.jpg

4. 🚀 Deploy:
   - Use trained model for production
   - For IoT/Edge: Convert to TensorFlow Lite
   - For Web: Use Flask/FastAPI endpoint
"""

# ============================================================================
# 📞 COMMANDS CHEAT SHEET
# ============================================================================
"""
View Dataset Info:
   python dataset_utils.py stats

Create Sample Data:
   python dataset_utils.py create_sample

Train Model:
   python train.py

Detect with Webcam:
   python detect.py --mode webcam

Detect in Video:
   python detect.py --mode video --source video.mp4 --save

Detect Single Image:
   python detect.py --mode image --source image.jpg

Interactive Mode:
   python detect.py
"""

# ============================================================================
# 🎯 EXPECTED TIMELINE
# ============================================================================
"""
1. Setup (5 mins):
   - pip install -r requirements.txt

2. Dataset Prep (varies):
   - Sample data: 1 min (python dataset_utils.py create_sample)
   - Your own data: 10-60 mins (collecting & organizing)

3. Training (varies):
   - Sample data (CPU): 2-3 minutes
   - Sample data (GPU): 30-60 seconds
   - Large dataset: 10-30 minutes

4. Testing (1-5 mins):
   - Run detection on images/video

Total: 20-90 mins depending on dataset size and hardware!
"""

# ============================================================================
# 🚀 NEXT STEPS
# ============================================================================
"""
1. Install dependencies: pip install -r requirements.txt
2. Prepare data: Add to dataset/ or python dataset_utils.py create_sample
3. Train: python train.py
4. Test: python detect.py
5. Review README.md for more options and features!

Happy detecting! 🔥🌫✅
"""
