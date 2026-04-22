# 🔥 Fire & Smoke Detection using Deep Learning

Early detection of fire and smoke in CCTV footage is critical to prevent accidents and reduce damage. This project uses **Deep Learning + Computer Vision** to detect fire and smoke visually in real time from CCTV video feeds.

## 🎯 Solution

A real-time AI system that:
- ✅ Detects fire and smoke from images/video
- ✅ Classifies scenes into **🔥 Fire**, **🌫 Smoke**, or **✅ Normal**
- ✅ Triggers alerts if fire/smoke detected
- ✅ Works with webcam, video files, or image inputs

## 🧠 Approach

### 1️⃣ Data Collection
Dataset organized as:
```
dataset/
 ├── fire/      (fire images)
 ├── smoke/     (smoke images)
 └── normal/    (normal scenes)
```

### 2️⃣ Data Preprocessing
- Resize images (128×128)
- Normalize pixel values (0–1)
- Data augmentation (rotation, flip, zoom)

### 3️⃣ Model Development
- **CNN Architecture** or **Transfer Learning (MobileNetV2)**
- Optimizer: Adam
- Loss: Categorical Crossentropy
- Epochs: 10–20

### 4️⃣ Model Evaluation
- Accuracy
- Precision & Recall
- Confusion Matrix
- F1 Score

### 5️⃣ Real-Time Detection
- Capture frames using OpenCV
- Preprocess frame
- Predict using trained model
- Display result + trigger alert

## 🏗️ System Architecture

```
CCTV Camera
     ↓
Frame Extraction (OpenCV)
     ↓
Image Preprocessing
     ↓
Deep Learning Model (CNN/MobileNetV2)
     ↓
Classification
     ↓
Alert System
```

## 🛠️ Tech Stack

- **Python** 3.8+
- **TensorFlow / Keras** - Deep Learning framework
- **OpenCV** - Computer Vision
- **NumPy** - Numerical computations
- **Matplotlib / Seaborn** - Visualization
- **scikit-learn** - Metrics & utilities

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- GPU support (optional, but recommended)

### Steps

1. **Clone repository**
```bash
git clone https://github.com/yourusername/fire-smoke-detection.git
cd fire-smoke-detection
```

2. **Create virtual environment** (recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Prepare dataset**
```
Download fire/smoke/normal images and organize them:
dataset/
 ├── fire/
 ├── smoke/
 └── normal/
```

## ▶️ Running the Project

### 1️⃣ Train the Model

```bash
python train.py
```

**Features:**
- Automatic data loading and preprocessing
- Choice between CNN and Transfer Learning (MobileNetV2)
- Data augmentation during training
- Training history visualization
- Model evaluation on test set
- Automatic model saving

**Output:**
- `models/fire_smoke_model.h5` - Trained model
- `training_history.png` - Training curves
- `confusion_matrix.png` - Model performance matrix

### 2️⃣ Real-Time Detection

#### Option A: Webcam Detection
```bash
python detect.py --mode webcam
```

**Controls:**
- Press `q` to quit
- Press `s` to save frame
- Press `r` to reset alert

#### Option B: Video File Detection
```bash
python detect.py --mode video --source path/to/video.mp4 --save
```

**Options:**
- `--save` - Save detection results to output video
- `--no-display` - Run without displaying results

#### Option C: Image Detection
```bash
python detect.py --mode image --source path/to/image.jpg
```

#### Interactive Mode (Default)
```bash
python detect.py
```
Select mode and follow prompts.

### Command-Line Arguments

```
--mode {webcam,video,image}    Detection mode (default: webcam)
--source PATH                  Path to video/image file
--model PATH                   Path to trained model
--camera INDEX                 Camera index for webcam (default: 0)
--save                         Save output video
--no-display                   Don't display results
```

## 📊 Expected Results

- **Accuracy:** 85%–95%
- **Real-time Performance:** 20-30 FPS on CPU
- **GPU Performance:** 60+ FPS
- **Detection Latency:** <100ms per frame

## 📂 Project Structure

```
fire-smoke-detection/
│
├── dataset/                    # Dataset directory
│   ├── fire/                  # Fire images
│   ├── smoke/                 # Smoke images
│   └── normal/                # Normal scene images
│
├── models/                     # Trained models storage
│   └── fire_smoke_model.h5   # Trained model (after running train.py)
│
├── config.py                   # Configuration settings
├── utils.py                    # Utility functions
├── train.py                    # Model training script
├── detect.py                   # Real-time detection script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Image properties
IMG_SIZE = 128                 # Image size (128x128)
BATCH_SIZE = 32                # Training batch size

# Model properties
NUM_EPOCHS = 20                # Number of training epochs
LEARNING_RATE = 0.001          # Learning rate

# Detection properties
CONFIDENCE_THRESHOLD = 0.7     # Alert threshold
ALERT_THRESHOLD = 0.8          # High confidence alert
```

## 📈 Model Architecture

### Option 1: CNN (Custom)
```
Input (128x128x3)
    ↓
Conv2D(32) + BatchNorm + MaxPool
    ↓
Conv2D(64) + BatchNorm + MaxPool
    ↓
Conv2D(128) + BatchNorm + MaxPool
    ↓
Conv2D(256) + BatchNorm + MaxPool
    ↓
GlobalAveragePooling
    ↓
Dense(512) + Dropout
    ↓
Dense(256) + Dropout
    ↓
Output(3) - Softmax
```

### Option 2: Transfer Learning (MobileNetV2)
- Pre-trained on ImageNet
- Faster training
- Better performance with limited data
- Recommended for production

## 🎓 Learning Resources

### Key Concepts
- **Convolutional Neural Networks (CNN)** - Feature extraction
- **Transfer Learning** - Leverage pre-trained models
- **Image Classification** - Multi-class classification
- **Data Augmentation** - Improve generalization
- **Real-time Processing** - Optimize inference

### Recommended Reading
- Deep Learning for Computer Vision (Stanford CS231n)
- TensorFlow Documentation: https://www.tensorflow.org/
- OpenCV Documentation: https://docs.opencv.org/

## 🔮 Future Improvements

- **IoT Integration** - MQTT alerts to smart devices
- **SMS/Email Notifications** - Real-time alerts
- **Object Detection** - YOLO for fire localization
- **Drone Monitoring** - Forest fire detection
- **Web Dashboard** - Live monitoring interface
- **Mobile App** - iOS/Android detection app
- **Edge Deployment** - TensorFlow Lite for edge devices

## 🎓 Applications

- 🏭 **Industrial Safety** - Factory fire detection
- 🌲 **Forest Monitoring** - Wildfire early warning
- 🏢 **Smart Buildings** - Automated fire response
- 👮 **Public Surveillance** - Security systems
- 🚒 **Emergency Response** - Faster alert dispatch

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see LICENSE.txt for details.

## 👥 Support

For issues and questions:
- Open an issue on GitHub
- Email: support@example.com
- Documentation: [Add link]

## 🙏 Acknowledgments

- TensorFlow/Keras team for excellent deep learning framework
- OpenCV community for computer vision tools
- Dataset providers and researchers

---

## 🚀 Quick Start Checklist

- [ ] ✅ Install Python 3.8+
- [ ] ✅ Clone repository
- [ ] ✅ Install dependencies: `pip install -r requirements.txt`
- [ ] ✅ Prepare dataset (fire/, smoke/, normal/ folders with images)
- [ ] ✅ Train model: `python train.py`
- [ ] ✅ Test detection: `python detect.py`

---

**Made with ❤️ for Fire Safety and Emergency Response**

Last Updated: March 2026
