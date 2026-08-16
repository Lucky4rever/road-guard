"""
Real-time camera service.
Connects to webcam, detects and CLASSIFIES road signs,
draws white contours with names, and announces them.
"""
import cv2
import numpy as np
import yaml
import time
import signal
import sys
from typing import Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.detector import RoadSignDetector, DetectedSign
from core.tts_engine import TTSEngine


class CameraService:
    """Real-time camera video stream processing service."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        cam_cfg = self.config["camera"]
        self.source = cam_cfg["source"]
        self.width = cam_cfg["width"]
        self.height = cam_cfg["height"]
        self.fps = cam_cfg["fps"]
        
        self.detector = RoadSignDetector(config_path, enable_classifier=True)
        self.tts = TTSEngine(**self.config["tts"])
        
        self._running = False
        self._cap: Optional[cv2.VideoCapture] = None
        
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        print("\n[CameraService] Shutdown signal received. Stopping...")
        self._running = False
    
    def start(self):
        """Start main camera processing loop."""
        self._cap = cv2.VideoCapture(self.source)
        
        if not self._cap.isOpened():
            print(f"[CameraService] Error: cannot open camera {self.source}")
            print("[CameraService] Try changing source in config.yaml")
            return
        
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        self._running = True
        frame_time = 1.0 / self.fps
        
        print("[CameraService] Camera started. Press 'q' to exit.")
        print("[CameraService] Signs highlighted with white contour + name.")
        
        while self._running:
            start_time = time.time()
            
            ret, frame = self._cap.read()
            if not ret:
                break
            
            annotated_frame, signs = self.detector.detect(frame)
            
            # Announce
            for sign in signs:
                self.tts.announce_sign(sign.sign_id)
            
            # Info panel
            info_lines = [
                f"Signs: {len(signs)}",
                f"FPS: {1.0 / (time.time() - start_time + 0.001):.1f}"
            ]
            for i, line in enumerate(info_lines):
                cv2.putText(annotated_frame, line, (10, 30 + i * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("Road Sign Detector", annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            elapsed = time.time() - start_time
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)
        
        self.stop()
    
    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()
        cv2.destroyAllWindows()
        print("[CameraService] Stopped.")


if __name__ == "__main__":
    service = CameraService()
    service.start()