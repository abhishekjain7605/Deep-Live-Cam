#!/usr/bin/env python3
# realtime_face_swap_mac.py - Optimized for real-time performance

import cv2
import numpy as np
import onnxruntime as ort
import time
from pathlib import Path

# Configuration
MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7.3/inswapper_128.onnx"
MODEL_PATH = str(Path.home() / ".insightface" / "models" / "inswapper_128.onnx")

class RealTimeFaceSwapper:
    def __init__(self):
        # Initialize with optimal settings
        self.detector = self._init_face_detector()
        self.swapper = self._init_face_swapper()
        self.last_time = time.time()
        self.fps = 0
        
    def _init_face_detector(self):
        # Use OpenCV's YuNet with optimized parameters
        detector = cv2.FaceDetectorYN.create(
            "face_detection_yunet_2023mar.onnx",  # More accurate than default
            "",
            (320, 320),
            0.8,  # Higher threshold for better quality
            0.3,
            5000
        )
        return detector
    
    def _init_face_swapper(self):
        # Download model if needed
        Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
        if not Path(MODEL_PATH).exists():
            print("Downloading face swap model...")
            import urllib.request
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        
        # Optimized session options
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # Try CoreML first, then fallback to CPU
        providers = ['CoreMLExecutionProvider', 'CPUExecutionProvider']
        return ort.InferenceSession(MODEL_PATH, sess_options=options, providers=providers)
    
    def _calculate_fps(self):
        now = time.time()
        self.fps = 1.0 / (now - self.last_time)
        self.last_time = now
    
    def process_frame(self, source_img, target_img):
        # Resize for faster processing (maintain aspect ratio)
        h, w = target_img.shape[:2]
        if w > 1280:  # Downscale if larger than 720p
            scale = 1280 / w
            target_img = cv2.resize(target_img, (0,0), fx=scale, fy=scale)
        
        # Detect faces (optimized)
        self.detector.setInputSize((target_img.shape[1], target_img.shape[0]))
        _, faces = self.detector.detect(target_img)
        
        if faces is None or len(faces) == 0:
            return target_img, 0
        
        # Get first face
        face = faces[0]
        x, y, w, h = [int(v) for v in face[:4]]
        
        # Face alignment (simplified but fast)
        face_region = target_img[y:y+h, x:x+w]
        resized_face = cv2.resize(face_region, (128, 128))
        
        # Prepare input tensors
        blob = cv2.dnn.blobFromImage(
            resized_face, 
            1.0/255, 
            (128, 128), 
            (0, 0, 0), 
            swapRB=True, 
            crop=False
        )
        
        # Run face swap
        result = self.swapper.run(None, {'target': blob})[0][0]
        result = np.transpose(result, (1, 2, 0))
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        result = (result * 255).astype(np.uint8)
        
        # Resize back and blend
        swapped_face = cv2.resize(result, (w, h))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (w//2, h//2), (w//2, h//2), 0, 0, 360, 255, -1)
        
        # Seamless cloning for better blending
        center = (x + w//2, y + h//2)
        output = cv2.seamlessClone(
            swapped_face, 
            target_img, 
            mask, 
            center, 
            cv2.NORMAL_CLONE
        )
        
        self._calculate_fps()
        return output, self.fps

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-Time Face Swapper for macOS')
    parser.add_argument('--source', required=True, help='Source face image')
    parser.add_argument('--target', default='webcam', help='Target (webcam or video path)')
    args = parser.parse_args()

    swapper = RealTimeFaceSwapper()
    source_img = cv2.imread(args.source)
    
    if args.target == 'webcam':
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            result, fps = swapper.process_frame(source_img, frame)
            
            # Display FPS
            cv2.putText(result, f"FPS: {fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Real-Time Face Swap', result)
            if cv2.waitKey(1) == ord('q'):
                break
        
        cap.release()
    else:
        # Video file processing
        cap = cv2.VideoCapture(args.target)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            result, _ = swapper.process_frame(source_img, frame)
            cv2.imshow('Video Face Swap', result)
            if cv2.waitKey(1) == ord('q'):
                break
        
        cap.release()
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()