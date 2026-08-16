#!/usr/bin/env python3
"""
Road Sign Detector v2 - with sign classification.

Supports three modes:
1. camera  - real-time from webcam
2. photo   - photo processing
3. video   - video file processing

Classification: ROI extraction + template database comparison (ORB + histogram).
"""
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from services.camera_service import CameraService
from services.photo_service import PhotoService
from services.video_service import VideoService


def print_banner():
    print(r"""
    +===============================================================+
    |           ROAD SIGN DETECTOR v2                               |
    |           Detector + classifier for road signs                |
    |           With database and template matching                 |
    +===============================================================+
    """)


def main():
    print_banner()
    
    parser = argparse.ArgumentParser(
        description="Road sign detector with classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  camera    Real-time from camera
  photo     Photo processing
  video     Video processing

Examples:
  python main.py camera
  python main.py photo ./test.jpg --display
  python main.py video ./dashcam.mp4 --display --skip 2
        """
    )
    
    subparsers = parser.add_subparsers(dest="mode", help="Mode")
    
    subparsers.add_parser("camera", help="Real-time from camera")
    
    photo_parser = subparsers.add_parser("photo", help="Photo processing")
    photo_parser.add_argument("input", help="Path to photo or directory")
    photo_parser.add_argument("--no-save", action="store_true")
    photo_parser.add_argument("--display", action="store_true")
    photo_parser.add_argument("--no-speak", action="store_true")
    
    video_parser = subparsers.add_parser("video", help="Video processing")
    video_parser.add_argument("input", help="Path to video file")
    video_parser.add_argument("--no-save", action="store_true")
    video_parser.add_argument("--display", action="store_true")
    video_parser.add_argument("--speak", action="store_true")
    video_parser.add_argument("--skip", type=int, default=0)
    
    args = parser.parse_args()
    
    if not args.mode:
        parser.print_help()
        sys.exit(1)
    
    if args.mode == "camera":
        print("[Main] Starting CAMERA")
        service = CameraService()
        service.start()
    
    elif args.mode == "photo":
        print(f"[Main] Starting PHOTO: {args.input}")
        service = PhotoService()
        path = os.path.abspath(args.input)
        
        if os.path.isdir(path):
            results = service.process_directory(path, save=not args.no_save)
            print(f"\nOK Processed {len(results)} files")
            print(f"Results: {service.output_dir}")
        else:
            result = service.process(
                path, save=not args.no_save,
                display=args.display, speak=not args.no_speak
            )
            print(f"\nOK Found {result['signs_count']} signs:")
            for sign in result["signs"]:
                print(f"   - {sign['name']} (id={sign['id']}, conf={sign['classification_conf']})")
            if result["output_path"]:
                print(f"Saved: {result['output_path']}")
    
    elif args.mode == "video":
        print(f"[Main] Starting VIDEO: {args.input}")
        service = VideoService()
        result = service.process(
            os.path.abspath(args.input),
            save=not args.no_save, display=args.display,
            speak=args.speak, skip_frames=args.skip
        )
        print(f"\nOK Done! Signs: {result['signs_count']}")
        if result["output_path"]:
            print(f"Saved: {result['output_path']}")


if __name__ == "__main__":
    main()