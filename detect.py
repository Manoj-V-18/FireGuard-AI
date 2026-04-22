"""
Fire & Smoke Detection - Real-Time Detection Script
Detects fire and smoke from webcam or video file using trained model
"""

import os
import sys
import cv2
import numpy as np
import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

import config
from utils import preprocess_frame, display_detection_result

class FireSmokeDetector:
    """Real-time fire and smoke detection system"""
    
    def __init__(self, model_path=None):
        """
        Initialize detector with trained model.
        
        Args:
            model_path: Path to trained model file
        """
        if model_path is None:
            model_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        print(f"📦 Loading model from {model_path}...")
        self.model = keras.models.load_model(model_path)
        print("✅ Model loaded successfully")
        
        self.img_size = config.IMG_SIZE
        self.class_labels = config.CLASS_LABELS
        self.confidence_threshold = config.CONFIDENCE_THRESHOLD
        self.alert_threshold = config.ALERT_THRESHOLD
        self.alert_active = False
        self.frame_count = 0
    
    def predict(self, frame):
        """
        Make prediction on a single frame.
        
        Args:
            frame: Input frame from camera/video
        
        Returns:
            Prediction probabilities
        """
        # Preprocess frame
        frame_batch = preprocess_frame(frame, self.img_size)
        
        # Make prediction
        predictions = self.model.predict(frame_batch, verbose=0)
        
        return predictions[0]
    
    def detect_from_webcam(self, camera_index=0, display=True):
        """
        Detect fire/smoke from webcam feed.
        
        Args:
            camera_index: Index of camera (default: 0)
            display: Whether to display results
        """
        print(f"📹 Initializing camera {camera_index}...")
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("❌ Failed to open camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("✅ Camera initialized")
        print("Press 'q' to quit, 's' to save frame, 'r' to reset")
        print("-" * 50)
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("❌ Failed to read frame")
                    break
                
                # Make prediction
                predictions = self.predict(frame)
                
                # Display result
                if display:
                    frame, alert = display_detection_result(
                        frame, predictions, self.class_labels, 
                        self.alert_threshold
                    )
                    
                    if alert and not self.alert_active:
                        self.alert_active = True
                        print(f"🚨 ALERT TRIGGERED!")
                    
                    # Add FPS counter
                    self.frame_count += 1
                    if self.frame_count % 30 == 0:
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    cv2.imshow("Fire & Smoke Detection", frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n👋 Exiting...")
                    break
                elif key == ord('s'):
                    filename = f"detection_frame_{self.frame_count}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"💾 Frame saved as {filename}")
                elif key == ord('r'):
                    self.alert_active = False
                    print("🔄 Alert reset")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def detect_from_video(self, video_path, display=True, save_output=False):
        """
        Detect fire/smoke from video file.
        
        Args:
            video_path: Path to video file
            display: Whether to display results
            save_output: Whether to save output video
        """
        if not os.path.exists(video_path):
            print(f"❌ Video file not found: {video_path}")
            return
        
        print(f"📹 Opening video: {video_path}")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print("❌ Failed to open video")
            return
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"  Frames: {total_frames}")
        print(f"  FPS: {fps}")
        print(f"  Resolution: {width}x{height}")
        
        # Setup output video writer if needed
        out = None
        if save_output:
            output_path = f"detection_{Path(video_path).stem}.avi"
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"📝 Output will be saved to {output_path}")
        
        print("Processing video...")
        frame_num = 0
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                # Make prediction
                predictions = self.predict(frame)
                
                # Display result
                if display:
                    frame, alert = display_detection_result(
                        frame, predictions, self.class_labels,
                        self.alert_threshold
                    )
                    
                    if alert and not self.alert_active:
                        self.alert_active = True
                        print(f"🚨 ALERT at frame {frame_num}")
                
                # Save frame if needed
                if save_output and out:
                    out.write(frame)
                
                # Display
                if display:
                    cv2.imshow("Fire & Smoke Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("Stopping playback...")
                        break
                
                frame_num += 1
                if frame_num % 30 == 0:
                    progress = (frame_num / total_frames) * 100
                    print(f"  Progress: {progress:.1f}% ({frame_num}/{total_frames})")
        
        finally:
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
        
        print(f"✅ Processing completed! Total frames processed: {frame_num}")
    
    def detect_from_image(self, image_path, display=True):
        """
        Detect fire/smoke from single image.
        
        Args:
            image_path: Path to image file
            display: Whether to display result
        """
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_path}")
            return
        
        print(f"🖼️  Loading image: {image_path}")
        frame = cv2.imread(image_path)
        
        if frame is None:
            print("❌ Failed to load image")
            return
        
        # Make prediction
        predictions = self.predict(frame)
        
        # Display result
        frame, alert = display_detection_result(
            frame, predictions, self.class_labels,
            self.alert_threshold
        )
        
        if display:
            cv2.imshow("Fire & Smoke Detection", frame)
            print("Press any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        # Save result
        output_path = f"detection_{Path(image_path).stem}.jpg"
        cv2.imwrite(output_path, frame)
        print(f"💾 Result saved to {output_path}")
        
        # Print prediction
        predicted_class = np.argmax(predictions)
        confidence = predictions[predicted_class]
        print(f"\n🎯 Prediction: {self.class_labels.get(predicted_class)}")
        print(f"📊 Confidence: {confidence:.2%}")

def main():
    """Main detection pipeline"""
    
    parser = argparse.ArgumentParser(
        description="Fire & Smoke Detection using Deep Learning"
    )
    parser.add_argument(
        "--mode", 
        choices=["webcam", "video", "image"],
        default="webcam",
        help="Detection mode"
    )
    parser.add_argument(
        "--source",
        type=str,
        help="Path to video or image file (required for video/image mode)"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Path to trained model"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index for webcam mode (default: 0)"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save output video (video mode only)"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't display results"
    )
    
    args = parser.parse_args()
    
    print("🔥 Fire & Smoke Detection System")
    print("=" * 50)
    
    try:
        # Initialize detector
        detector = FireSmokeDetector(args.model)
        
        # Run detection
        print(f"\n📍 Mode: {args.mode.upper()}")
        print("-" * 50)
        
        if args.mode == "webcam":
            detector.detect_from_webcam(
                camera_index=args.camera,
                display=not args.no_display
            )
        
        elif args.mode == "video":
            if not args.source:
                print("❌ Please provide video path with --source")
                return
            detector.detect_from_video(
                video_path=args.source,
                display=not args.no_display,
                save_output=args.save
            )
        
        elif args.mode == "image":
            if not args.source:
                print("❌ Please provide image path with --source")
                return
            detector.detect_from_image(
                image_path=args.source,
                display=not args.no_display
            )
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # If no arguments, run in interactive mode
    if len(sys.argv) == 1:
        print("🔥 Fire & Smoke Detection System")
        print("=" * 50)
        print("\nSelect mode:")
        print("1. Webcam detection")
        print("2. Video file detection")
        print("3. Image detection")
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == "1":
            detector = FireSmokeDetector()
            detector.detect_from_webcam()
        elif choice == "2":
            video_path = input("Enter video file path: ").strip()
            detector = FireSmokeDetector()
            detector.detect_from_video(video_path)
        elif choice == "3":
            image_path = input("Enter image file path: ").strip()
            detector = FireSmokeDetector()
            detector.detect_from_image(image_path)
        else:
            print("❌ Invalid choice")
    else:
        main()
