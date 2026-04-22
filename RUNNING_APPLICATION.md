# 🚀 How to Run Fire & Smoke Detection Application

## Prerequisites
- Python 3.8+ installed
- 4GB RAM minimum (8GB recommended)
- Webcam or video file for detection

---

## ⚡ Quick Start (5 Minutes)

### Step 1: Install Dependencies
Open PowerShell/Terminal in your project directory and run:

```powershell
pip install -r requirements.txt
```

Wait for installation to complete (5-10 minutes depending on internet speed).

### Step 2: Create Sample Data (Optional - for Testing)
```powershell
python dataset_utils.py create_sample
```

This creates 50 sample images each for fire, smoke, and normal scenes for quick testing.

### Step 3: Train the Model
```powershell
python train.py
```

When prompted:
```
Use Transfer Learning (MobileNetV2)? (y/n): y
```

Select **'y'** for faster training with pre-trained model.

**What happens:**
- Loads and preprocesses images
- Trains for 20 epochs
- Generates performance charts
- Saves model to `models/fire_smoke_model.h5`

**Duration:**
- Sample data: 2-5 minutes (CPU) / 30-60 seconds (GPU)
- Full dataset: 10-30 minutes

### Step 4: Run Real-Time Detection

#### Option A: Interactive Mode (Easiest)
```powershell
python detect.py
```

Choose from menu:
```
Select mode:
1. Webcam detection
2. Video file detection
3. Image detection
```

#### Option B: Webcam (Direct)
```powershell
python detect.py --mode webcam
```

**Controls:**
- **q** - Quit
- **s** - Save current frame
- **r** - Reset alert

#### Option C: Video File
```powershell
python detect.py --mode video --source "path\to\video.mp4"
```

#### Option D: Image
```powershell
python detect.py --mode image --source "path\to\image.jpg"
```

---

## 🎯 Detailed Workflow

### Full Training & Testing Workflow

```bash
# 1. Create sample dataset
python dataset_utils.py create_sample

# View dataset statistics
python dataset_utils.py stats

# 2. Train model
python train.py
# Follow prompts - choose transfer learning for best results

# 3. Test on images
python detect.py --mode image --source dataset/fire/fire_001.jpg

# 4. Test on video
python detect.py --mode video --source "test_video.mp4" --save

# 5. Real-time webcam
python detect.py --mode webcam
```

---

## 📊 What Happens During Training

```
Training Phase:
  ✅ Load dataset from dataset/ folder
  ✅ Split into train/val/test (80/10/10)
  ✅ Preprocess images (resize to 128x128, normalize)
  ✅ Apply data augmentation
  ✅ Train model for 20 epochs
  ✅ Validate on each epoch
  ✅ Show progress bar

Evaluation Phase:
  ✅ Test on unseen test set
  ✅ Calculate accuracy, precision, recall
  ✅ Generate confusion matrix
  ✅ Generate training curves

Output:
  📁 models/fire_smoke_model.h5  ← Trained model
  📊 training_history.png         ← Training curves
  📊 confusion_matrix.png         ← Performance matrix
  📈 Console output               ← Metrics
```

---

## 🎬 What Happens During Detection

```
Real-Time Detection:
  1. Capture frame from camera/video
  2. Resize to 128×128 pixels
  3. Normalize pixel values (0-1)
  4. Feed to trained model
  5. Get predictions: [Fire_prob, Smoke_prob, Normal_prob]
  6. Display top prediction with confidence
  7. If confidence > threshold → ALERT
  8. Show on screen with color coding:
     🔴 RED  = Fire detected
     🔵 BLUE = Smoke detected
     🟢 GREEN = Normal scene
     🔴 BORDER = ALERT triggered
```

---

## 🔧 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'tensorflow'"
**Solution:**
```powershell
pip install tensorflow --upgrade
```

### Issue: "OpenCV not found"
**Solution:**
```powershell
pip install opencv-python --upgrade
```

### Issue: Dataset not found during training
**Solution:**
```powershell
# Create sample data
python dataset_utils.py create_sample

# OR add your own images:
# - Create: dataset/fire/, dataset/smoke/, dataset/normal/
# - Add images to each folder
```

### Issue: Webcam not working
**Solution:**
```powershell
# Try different camera index:
python detect.py --mode webcam --camera 1

# Or test camera availability:
python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"
```

### Issue: "Model not found" during detection
**Solution:**
```powershell
# Train model first
python train.py

# Or specify model path
python detect.py --model "path/to/your/model.h5"
```

### Issue: Out of memory error
**Solution:**
```powershell
# Reduce batch size in config.py:
# BATCH_SIZE = 16  (change from 32)

# Or reduce image size:
# IMG_SIZE = 64  (change from 128)
```

---

## 📈 Monitoring Progress

### During Training
```
Watch for:
  ✅ Accuracy increasing each epoch
  ✅ Loss decreasing each epoch
  ✅ val_accuracy similar to training accuracy
  ⚠️ If val_accuracy much lower → model overfitting
```

### After Training
Check generated files:
- **training_history.png** - Should show curves trending up for accuracy
- **confusion_matrix.png** - Should have high diagonal values
- **Console output** - Look for accuracy > 80%

### During Detection
Watch for:
```
- Frame counter showing FPS
- Prediction class and confidence %
- RED BORDER = Alert triggered
- Fast response time (< 100ms per frame)
```

---

## 🎓 Configuration Options

Edit `config.py` to customize:

```python
# Image size (smaller = faster, less accurate)
IMG_SIZE = 128

# Batch size (smaller = less memory, slower training)
BATCH_SIZE = 32

# Training epochs (more = better but slower)
NUM_EPOCHS = 20

# Detection sensitivity (lower = more alerts)
ALERT_THRESHOLD = 0.8

# Model file path
MODEL_NAME = "fire_smoke_model.h5"
```

---

## 📝 File Organization Reference

```
d:\DLCV\
├── 📂 dataset/
│   ├── fire/         ← Add fire images here
│   ├── smoke/        ← Add smoke images here
│   └── normal/       ← Add normal scene images here
│
├── 📂 models/
│   └── fire_smoke_model.h5  ← Model after training
│
├── 🐍 train.py       ← Run to train model
├── 🐍 detect.py      ← Run for detection
├── 🐍 config.py      ← Settings
├── 🐍 utils.py       ← Helper functions
├── 🐍 dataset_utils.py
├── 🐍 setup_test.py  ← Check environment
│
├── 📊 training_history.png  ← Generated after training
├── 📊 confusion_matrix.png  ← Generated after training
│
├── 📄 requirements.txt
├── README.md
└── QUICKSTART.md
```

---

## ⏱️ Expected Timeline

| Task | Time | Hardware |
|------|------|----------|
| Install dependencies | 5-10 min | N/A |
| Create sample data | 1 min | N/A |
| Train (sample data) | 2-5 min | CPU |
| Train (sample data) | 30-60 sec | GPU |
| Test detection | 1-2 min | N/A |
| **Total** | **10-20 min** | **CPU** |
| **Total** | **8-12 min** | **GPU** |

---

## 🚀 Advanced Usage

### Save Detection Output
```powershell
python detect.py --mode video --source "video.mp4" --save
# Creates: detection_*.avi file
```

### Run Without Display (Headless)
```powershell
python detect.py --mode video --source "video.mp4" --no-display --save
```

### Custom Model Path
```powershell
python detect.py --model "custom/path/model.h5" --mode webcam
```

### Bulk Image Detection
```powershell
for ($file in Get-ChildItem "test_images" -Filter "*.jpg") {
    python detect.py --mode image --source $file.FullName
}
```

---

## ✅ Verification Checklist

After running, verify:

- [ ] Dependencies installed without errors
- [ ] Sample data created (50 images per class)
- [ ] Model trained successfully (model file exists)
- [ ] training_history.png shows good curves
- [ ] confusion_matrix.png shows high accuracy
- [ ] Detection runs on webcam/video
- [ ] Alerts trigger correctly

---

## 📞 Quick Command Reference

```powershell
# Setup
pip install -r requirements.txt
python dataset_utils.py create_sample

# Training  
python train.py

# Testing
python detect.py                    # Interactive
python detect.py --mode webcam      # Webcam
python detect.py --mode video --source "video.mp4"  # Video
python detect.py --mode image --source "image.jpg"  # Image

# Utilities
python dataset_utils.py stats       # Dataset info
python setup_test.py               # Check environment
```

---

## 🎉 Ready to Go!

Your Fire & Smoke Detection application is now ready. Choose your path:

1. **Quick Test (5 min):** Create sample data → Train → Detect
2. **Full Production (30+ min):** Add real data → Train → Deploy
3. **Custom Setup:** Modify config.py → Train → Integrate

**Next Step:** Run `python detect.py` and start detecting! 🔥🌫✅

---

*Last Updated: March 2026*
