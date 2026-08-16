"""
Photo processing service with sign classification.
"""
import cv2
import os
import yaml
from pathlib import Path
from typing import List, Optional
from datetime import datetime

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.detector import RoadSignDetector, DetectedSign
from core.tts_engine import TTSEngine


class PhotoService:
    """Static image processing service with classification."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.detector = RoadSignDetector(config_path, enable_classifier=True)
        self.tts = TTSEngine(**self.config["tts"])
        
        photo_cfg = self.config["services"]["photo"]
        self.output_dir = Path(photo_cfg["output_dir"])
        self.supported_formats = photo_cfg["supported_formats"]
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def process(self, image_path: str, save: bool = True, 
                display: bool = False, speak: bool = True) -> dict:
        path = Path(image_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {image_path}")
        
        if path.suffix.lower() not in self.supported_formats:
            raise ValueError(f"Unsupported format: {path.suffix}")
        
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot load: {image_path}")
        
        annotated_frame, signs = self.detector.detect(frame)
        
        if speak:
            for sign in signs:
                self.tts.announce_sign(sign.sign_id)
        
        output_path = None
        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_name = f"{path.stem}_detected_{timestamp}{path.suffix}"
            output_path = self.output_dir / output_name
            cv2.imwrite(str(output_path), annotated_frame)
        
        if display:
            cv2.imshow("Photo Detection Result", annotated_frame)
            print("Press any key...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        results = {
            "input_path": str(path),
            "output_path": str(output_path) if output_path else None,
            "image_size": frame.shape[:2],
            "signs_count": len(signs),
            "signs": []
        }
        
        for sign in signs:
            results["signs"].append({
                "id": sign.sign_id,
                "name": sign.sign_name,
                "color": sign.color,
                "shape": sign.shape,
                "bbox": sign.bbox,
                "detection_conf": round(sign.confidence, 3),
                "classification_conf": round(sign.classification_conf, 3)
            })
        
        return results
    
    def process_directory(self, dir_path: str, save: bool = True) -> List[dict]:
        dir_path = Path(dir_path)
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")
        
        results = []
        for ext in self.supported_formats:
            for file_path in dir_path.glob(f"*{ext}"):
                try:
                    result = self.process(str(file_path), save=save, 
                                          display=False, speak=False)
                    results.append(result)
                    print(f"OK {file_path.name} - {result['signs_count']} signs")
                except Exception as e:
                    print(f"ERR {file_path.name}: {e}")
        
        return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Photo processing")
    parser.add_argument("input", help="Path to photo or directory")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--no-speak", action="store_true")
    
    args = parser.parse_args()
    
    service = PhotoService()
    path = Path(args.input)
    
    if path.is_dir():
        results = service.process_directory(args.input, save=not args.no_save)
        print(f"\nProcessed {len(results)} files. Results: {service.output_dir}")
    else:
        result = service.process(
            args.input,
            save=not args.no_save,
            display=args.display,
            speak=not args.no_speak
        )
        print(f"\nFound {result['signs_count']} signs:")
        for sign in result["signs"]:
            print(f"  - {sign['name']} (conf={sign['classification_conf']})")
        if result["output_path"]:
            print(f"Saved: {result['output_path']}")