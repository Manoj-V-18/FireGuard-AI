# 🔥 Fire & Smoke Detection - Application Ready!

Your complete Fire & Smoke Detection application is now set up and ready to run.

## 🚀 Quick Start (Choose Your Method)

### **Method 1: Interactive Menu (Easiest for Windows)**

#### For Command Prompt (cmd):
```bash
run.bat
```

#### For PowerShell:
```powershell
.\run.ps1
```

Then follow the on-screen menu to:
1. Install dependencies
2. Create sample data
3. Train model
4. Run detection

---

### **Method 2: Step-by-Step Commands**

Open PowerShell/Command Prompt in the project directory:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create sample data for testing
python dataset_utils.py create_sample

# 3. Train the model
python train.py
# Choose: Use Transfer Learning? (y/n): y

# 4. Run detection
python detect.py
# Then select: 1. Webcam detection
```

---

### **Method 3: Direct Command Line**

```bash
# One-liner for quick test (after pip install)
python dataset_utils.py create_sample && python train.py

# Then detect
python detect.py --mode webcam
```

---

## 📊 Project Files Overview

```
d:\DLCV\
├── 🎯 RUNNING_APPLICATION.md     ← Detailed running guide
├── 🎯 README.md                  ← Full documentation
├── 🎯 QUICKSTART.md              ← Quick reference
│
├── 🐍 train.py                   ← Main training script
├── 🐍 detect.py                  ← Detection script
├── 🐍 config.py                  ← Settings
├── 🐍 utils.py                   ← Utilities
├── 🐍 dataset_utils.py           ← Dataset tools
├── 🐍 setup_test.py              ← Environment test
│
├── 🠻 run.bat                     ← Windows batch menu
├── 🠻 run.ps1                     ← PowerShell menu
│
├── 📂 dataset/                   ← Your images go here
│   ├── fire/
│   ├── smoke/
│   └── normal/
│
├── 📂 models/                    ← Trained models saved here
│   └── fire_smoke_model.h5       ← After first training
│
└── 📄 requirements.txt            ← Dependencies
```

---

## ✅ What's Included

✅ **Training System**
- CNN and Transfer Learning (MobileNetV2) options
- Automatic data preprocessing
- Data augmentation
- Model evaluation with metrics

✅ **Detection System**
- Webcam real-time detection
- Video file detection
- Image detection
- Alert triggers for fire/smoke

✅ **Utilities**
- Sample data generation
- Dataset organization tools
- Performance visualization
- Environment testing

✅ **Documentation**
- Complete README
- Quick start guide
- Running instructions
- Configuration guide

---

## 🎬 First Run Steps

### Step 1: Check Environment (30 seconds)
```bash
python setup_test.py
```
This checks if Python and libraries are available.

### Step 2: Install Missing Packages (5-10 minutes)
```bash
pip install -r requirements.txt
```

### Step 3: Create Sample Data (1 minute)
```bash
python dataset_utils.py create_sample
```
Creates 50 sample images for each class (fire, smoke, normal).

### Step 4: Train Model (2-5 minutes on CPU, 30-60 seconds on GPU)
```bash
python train.py
```

When asked "Use Transfer Learning (MobileNetV2)? (y/n):" → **Press 'y'**

**What you'll see:**
```
🔥 Fire & Smoke Detection - Training Pipeline
==================================================
📊 Dataset Statistics:
  fire: 50 images
  smoke: 50 images
  normal: 50 images
✅ Loaded 150 images
🔀 Splitting data into train/val/test...
  Train: 96
  Validation: 24
  Test: 30
🧠 Building model...
Transfer Learning model (MobileNetV2) built
🚀 Training model...
Epoch 1/20
[================================] - 2s 45ms/step - loss: 0.8234 - accuracy: 0.6875
... (more epochs)
Epoch 20/20
[================================] - 1s 40ms/step - loss: 0.0234 - accuracy: 0.9792
✅ Model saved to models/fire_smoke_model.h5
✅ Training completed successfully!
```

Generated files:
- `models/fire_smoke_model.h5` - Your trained model
- `training_history.png` - Performance charts
- `confusion_matrix.png` - Accuracy matrix

### Step 5: Run Detection (Real-time!)
```bash
python detect.py
```

Select option: `1. Webcam detection`

**Webcam Mode Controls:**
- **q** - Quit
- **s** - Save current frame
- **r** - Reset alert

**What you'll see:**
```
Detection output:
┌─────────────────────────────────────┐
│  🔥 Fire - 95.23%                  │
│                                     │
│  [Live camera feed here]            │
│  ⚠ ALERT (red border)              │
│                                     │
│  FPS: 25.3                          │
└─────────────────────────────────────┘
```

---

## 🎓 Learning What's Happening

### During Training
The model learns to identify three things:
- 🔥 **Fire** - orange/red flames
- 🌫️ **Smoke** - gray/white smoke
- ✅ **Normal** - regular scenes

Training metrics shown:
- **Loss** - Should decrease (model learning better)
- **Accuracy** - Should increase (more correct predictions)
- **Epoch** - Complete passes through dataset

### During Detection
The model analyzes each frame:
1. Resizes image to 128×128 pixels
2. Normalizes pixel values
3. Feeds through trained network
4. Returns probabilities:
   - Fire confidence: X%
   - Smoke confidence: Y%
   - Normal confidence: Z%
5. Shows highest confidence result
6. Triggers alert if confidence > threshold

---

## 🔧 Common Tasks

### Add Your Own Images
```
1. Create folders: dataset/fire/, dataset/smoke/, dataset/normal/
2. Add your JPG/PNG images to each folder
3. Run: python train.py
```

### Test on Video File
```bash
python detect.py --mode video --source "path/to/video.mp4" --save
```

### Test on Single Image
```bash
python detect.py --mode image --source "path/to/image.jpg"
```

### View Dataset Info
```bash
python dataset_utils.py stats
```

### Adjust Settings
```bash
Edit config.py:
- IMG_SIZE = 128 (image size)
- NUM_EPOCHS = 20 (training iterations)
- ALERT_THRESHOLD = 0.8 (alert sensitivity)
```

---

## 🆘 Troubleshooting

**Q: "No module named 'tensorflow'"**
A: Run `pip install tensorflow`

**Q: "Camera not working"**
A: Try `python detect.py --mode webcam --camera 1`

**Q: "Training is too slow"**
A: Use GPU if available, or reduce image size in config.py

**Q: "Out of memory"**
A: Reduce BATCH_SIZE in config.py

**Q: "Model not found"**
A: Run training first: `python train.py`

See [RUNNING_APPLICATION.md](RUNNING_APPLICATION.md) for complete troubleshooting guide.

---

## 📈 Next Steps After First Run

✅ **Success!** You've:
1. Set up the environment
2. Created sample data
3. Trained a deep learning model
4. Run real-time detection

Now you can:
- Add real fire/smoke images and retrain
- Deploy to production
- Integrate with IoT systems
- Create web interface
- Optimize for mobile devices

---

## 💡 Pro Tips

1. **Better Results:** Add 200+ real images per class
2. **Faster Training:** Use GPU (CUDA support)
3. **Faster Detection:** Reduce IMG_SIZE to 64
4. **Production:** Use Transfer Learning (MobileNetV2)
5. **Deployment:** Convert to TensorFlow Lite for edge devices

---

## 🎯 You're All Set!

Your Fire & Smoke Detection system is ready. Choose how you want to start:

**Option 1 - Interactive Menu:**
```bash
run.ps1        # PowerShell
# or
run.bat        # Command Prompt
```

**Option 2 - Quick Demo:**
```bash
python dataset_utils.py create_sample
python train.py
python detect.py
```

**Option 3 - Full Production:**
- Add 200+ real images per class
- Run training
- Deploy model

---

**Let's Get Started! 🚀🔥**

Run your preferred command above and start detecting fire and smoke in real-time!
