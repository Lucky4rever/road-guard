"""
Video file processing service with sign classification.
"""
import cv2
import os
import yaml
from pathlib import Path
from typing import Optional, List, Dict
from datetime import datetime
import time

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.detector import RoadSignDetector, DetectedSign
from core.tts_engine import TTSEngine


class VideoService:
    """Video file processing service with detection and classification."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.detector = RoadSignDetector(config_path, enable_classifier=True)
        self.tts = TTSEngine(**self.config["tts"])
        
        video_cfg = self.config["services"]["video"]
        self.output_dir = Path(video_cfg["output_dir"])
        self.codec = video_cfg["codec"]
        self.output_extension = video_cfg["output_extension"]
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def process(self, video_path: str, save: bool = True,
                display: bool = False, speak: bool = False,
                skip_frames: int = 0) -> dict:
        path = Path(video_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open: {video_path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"[VideoService] Processing: {path.name}")
        print(f"[VideoService] {width}x{height}, FPS: {fps:.1f}, Frames: {total_frames}")
        
        writer = None
        output_path = None
        
        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_name = f"{path.stem}_detected_{timestamp}{self.output_extension}"
            output_path = self.output_dir / output_name
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        frame_count = 0
        processed_count = 0
        all_signs: List[Dict] = []
        unique_signs = set()
        
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            if skip_frames == 0 or frame_count % (skip_frames + 1) == 0:
                annotated_frame, signs = self.detector.detect(frame)
                processed_count += 1
                
                for sign in signs:
                    sign_key = f"{sign.sign_id}_{sign.center}"
                    if sign_key not in unique_signs and sign.sign_id != "unknown":
                        unique_signs.add(sign_key)
                        all_signs.append({
                            "frame": frame_count,
                            "id": sign.sign_id,
                            "name": sign.sign_name,
                            "color": sign.color,
                            "shape": sign.shape,
                            "classification_conf": round(sign.classification_conf, 3)
                        })
                        
                        if speak:
                            self.tts.announce_sign(sign.sign_id)
            else:
                annotated_frame = frame
            
            if writer:
                writer.write(annotated_frame)
            
            if display:
                progress = f"Frame: {frame_count}/{total_frames} | Signs: {len(unique_signs)}"
                cv2.putText(annotated_frame, progress, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Video Processing", annotated_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[VideoService] Interrupted")
                    break
        
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        elapsed = time.time() - start_time
        
        result = {
            "input_path": str(path),
            "output_path": str(output_path) if output_path else None,
            "video_info": {
                "width": width, "height": height,
                "fps": round(fps, 2), "total_frames": total_frames,
                "duration_sec": round(total_frames / fps, 2) if fps > 0 else 0
            },
            "processing": {
                "frames_processed": processed_count,
                "processing_time_sec": round(elapsed, 2),
                "avg_fps": round(processed_count / elapsed, 2) if elapsed > 0 else 0
            },
            "signs_count": len(unique_signs),
            "signs": all_signs
        }
        
        print(f"[VideoService] Done in {elapsed:.1f}s. Found {len(unique_signs)} unique signs.")
        if output_path:
            print(f"[VideoService] Result: {output_path}")
        
        return result
    
    def process_with_preview(self, video_path: str, skip_frames: int = 2) -> dict:
        return self.process(video_path, save=True, display=True, 
                           speak=False, skip_frames=skip_frames)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Video processing")
    parser.add_argument("input", help="Path to video file")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--skip", type=int, default=0)
    
    args = parser.parse_args()
    
    service = VideoService()
    result = service.process(
        args.input,
        save=not args.no_save,
        display=args.display,
        speak=args.speak,
        skip_frames=args.skip
    )
    
    print(f"\nResult:")
    print(f"  Frames: {result['processing']['frames_processed']}")
    print(f"  Time: {result['processing']['processing_time_sec']}s")
    print(f"  Unique signs: {result['signs_count']}")
    
    if result["signs"]:
        print("  Found:")
        for sign in result["signs"]:
            print(f"    - Frame {sign['frame']}: {sign['name']} (conf: {sign['classification_conf']})")