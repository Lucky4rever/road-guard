"""
Helper utilities for Road Sign Detector.
"""
import cv2
import numpy as np
from typing import Tuple


def generate_test_image(width: int = 800, height: int = 600) -> np.ndarray:
    """Generate test image with primitive road signs."""
    img = np.full((height, width, 3), (80, 80, 80), dtype=np.uint8)
    img[:height//3, :] = (200, 150, 100)
    img[height//3:, :] = (80, 120, 60)
    
    road_top = height // 2
    road_bottom = height - 50
    cv2.rectangle(img, (200, road_top), (600, road_bottom), (80, 80, 80), -1)
    
    for y in range(road_top, road_bottom, 80):
        cv2.rectangle(img, (390, y), (410, y + 40), (255, 255, 255), -1)
    
    # STOP
    cx1, cy1, r1 = 280, 200, 50
    points = []
    for i in range(8):
        angle = i * np.pi / 4 - np.pi / 8
        x = int(cx1 + r1 * np.cos(angle))
        y = int(cy1 + r1 * np.sin(angle))
        points.append([x, y])
    pts = np.array(points, np.int32)
    cv2.fillPoly(img, [pts], (0, 0, 200))
    cv2.polylines(img, [pts], True, (255, 255, 255), 3)
    cv2.putText(img, "STOP", (cx1 - 35, cy1 + 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Speed 60
    cx2, cy2, r2 = 500, 200, 50
    cv2.circle(img, (cx2, cy2), r2, (200, 100, 0), -1)
    cv2.circle(img, (cx2, cy2), r2, (255, 255, 255), 3)
    cv2.circle(img, (cx2, cy2), r2 - 8, (255, 255, 255), 2)
    cv2.putText(img, "60", (cx2 - 25, cy2 + 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    
    # Warning triangle
    cx3, cy3, s3 = 400, 380, 60
    triangle = np.array([
        [cx3, cy3 - s3], [cx3 - s3, cy3 + s3//2], [cx3 + s3, cy3 + s3//2]
    ], np.int32)
    cv2.fillPoly(img, [triangle], (0, 200, 200))
    cv2.polylines(img, [triangle], True, (0, 0, 0), 3)
    cv2.putText(img, "!", (cx3 - 8, cy3 + 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    
    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    return img


def generate_realistic_test_image(width: int = 1024, height: int = 768) -> np.ndarray:
    """
    Generate realistic test image with road signs.
    With shadows, perspective, noise - closer to real conditions.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Sky gradient
    for y in range(height // 2):
        ratio = y / (height // 2)
        b = int(180 - ratio * 40)
        g = int(200 - ratio * 30)
        r = int(220 - ratio * 20)
        img[y, :] = (b, g, r)
    
    # Road
    road_top = height // 2
    road_bottom = height - 30
    
    cv2.rectangle(img, (0, road_top), (width, road_bottom), (60, 60, 60), -1)
    
    # Perspective markings
    for i in range(8):
        y = road_top + int((road_bottom - road_top) * (i / 8))
        next_y = road_top + int((road_bottom - road_top) * ((i + 1) / 8))
        w = 20 + i * 8
        x = width // 2 - w // 2
        cv2.rectangle(img, (x, y), (x + w, next_y - 15), (200, 200, 200), -1)
    
    # Grass
    cv2.rectangle(img, (0, road_bottom), (width, height), (50, 100, 40), -1)
    
    # Signs
    _draw_stop_sign(img, 200, 220, 55)
    _draw_speed_limit_sign(img, 800, 240, 50, "60")
    _draw_warning_triangle(img, 820, 420, 55, "!")
    _draw_pedestrian_sign(img, 180, 450, 50)
    _draw_roundabout_sign(img, 520, 180, 35)
    
    # Trees on horizon
    for x in range(50, width, 150):
        h = 40 + np.random.randint(20)
        cv2.ellipse(img, (x, road_top), (20, h), 0, 0, 360, (30, 60, 25), -1)
    
    # Noise + blur
    noise = np.random.normal(0, 3, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    
    return img


def _draw_stop_sign(img: np.ndarray, cx: int, cy: int, r: int):
    """Draw STOP sign with shadow."""
    shadow_pts = []
    for i in range(8):
        angle = i * np.pi / 4 - np.pi / 8
        x = int(cx + 8 + (r - 2) * np.cos(angle))
        y = int(cy + 8 + (r - 2) * np.sin(angle))
        shadow_pts.append([x, y])
    cv2.fillPoly(img, [np.array(shadow_pts, np.int32)], (30, 30, 30))
    
    pts = []
    for i in range(8):
        angle = i * np.pi / 4 - np.pi / 8
        x = int(cx + r * np.cos(angle))
        y = int(cy + r * np.sin(angle))
        pts.append([x, y])
    pts = np.array(pts, np.int32)
    
    cv2.fillPoly(img, [pts], (0, 0, 180))
    cv2.polylines(img, [pts], True, (220, 220, 220), 4)
    cv2.polylines(img, [pts], True, (0, 0, 0), 1)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = "STOP"
    (tw, th), _ = cv2.getTextSize(text, font, 0.7, 2)
    tx, ty = cx - tw // 2, cy + th // 2
    cv2.putText(img, text, (tx, ty), font, 0.7, (220, 220, 220), 2)

def _draw_speed_limit_sign(img: np.ndarray, cx: int, cy: int, r: int, speed: str):
    """Draw speed limit sign."""
    cv2.circle(img, (cx + 6, cy + 6), r, (30, 30, 30), -1)
    cv2.circle(img, (cx, cy), r, (220, 220, 220), -1)
    cv2.circle(img, (cx, cy), r, (0, 0, 0), 2)
    cv2.circle(img, (cx, cy), r - 4, (0, 0, 180), 3)
    cv2.circle(img, (cx, cy), r - 10, (0, 0, 180), 2)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(speed, font, 1.0, 3)
    tx, ty = cx - tw // 2, cy + th // 2
    cv2.putText(img, speed, (tx, ty), font, 1.0, (30, 30, 30), 3)


def _draw_warning_triangle(img: np.ndarray, cx: int, cy: int, s: int, symbol: str):
    """Draw warning triangle."""
    shadow = np.array([
        [cx + 5, cy - s + 5], [cx - s + 5, cy + s//2 + 5], [cx + s + 5, cy + s//2 + 5]
    ], np.int32)
    cv2.fillPoly(img, [shadow], (30, 30, 30))
    
    triangle = np.array([
        [cx, cy - s], [cx - s, cy + s//2], [cx + s, cy + s//2]
    ], np.int32)
    cv2.fillPoly(img, [triangle], (0, 200, 220))
    cv2.polylines(img, [triangle], True, (0, 0, 0), 3)
    
    inner = np.array([
        [cx, cy - s + 8], [cx - s + 10, cy + s//2 - 5], [cx + s - 10, cy + s//2 - 5]
    ], np.int32)
    cv2.polylines(img, [inner], True, (0, 0, 180), 2)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "!", (cx - 6, cy + 15), font, 1.2, (0, 0, 0), 3)


def _draw_pedestrian_sign(img: np.ndarray, cx: int, cy: int, s: int):
    """Draw pedestrian crossing sign."""
    shadow = np.array([
        [cx + 5, cy - s + 5], [cx - s + 5, cy + s//2 + 5], [cx + s + 5, cy + s//2 + 5]
    ], np.int32)
    cv2.fillPoly(img, [shadow], (30, 30, 30))
    
    triangle = np.array([
        [cx, cy - s], [cx - s, cy + s//2], [cx + s, cy + s//2]
    ], np.int32)
    cv2.fillPoly(img, [triangle], (0, 200, 220))
    cv2.polylines(img, [triangle], True, (0, 0, 0), 3)
    
    cv2.circle(img, (cx, cy - 10), 6, (0, 0, 0), -1)
    cv2.line(img, (cx, cy - 4), (cx, cy + 15), (0, 0, 0), 3)
    cv2.line(img, (cx, cy + 5), (cx - 10, cy - 5), (0, 0, 0), 3)
    cv2.line(img, (cx, cy + 5), (cx + 10, cy - 5), (0, 0, 0), 3)
    cv2.line(img, (cx, cy + 15), (cx - 8, cy + 30), (0, 0, 0), 3)
    cv2.line(img, (cx, cy + 15), (cx + 8, cy + 30), (0, 0, 0), 3)


def _draw_roundabout_sign(img: np.ndarray, cx: int, cy: int, r: int):
    """Draw roundabout sign."""
    cv2.circle(img, (cx + 4, cy + 4), r, (30, 30, 30), -1)
    cv2.circle(img, (cx, cy), r, (0, 200, 220), -1)
    cv2.circle(img, (cx, cy), r, (0, 0, 0), 2)
    cv2.circle(img, (cx, cy), r - 6, (0, 0, 0), 2)
    
    for angle in [0, np.pi * 2/3, np.pi * 4/3]:
        x1 = int(cx + (r - 15) * np.cos(angle))
        y1 = int(cy + (r - 15) * np.sin(angle))
        x2 = int(cx + (r - 5) * np.cos(angle + 0.3))
        y2 = int(cy + (r - 5) * np.sin(angle + 0.3))
        cv2.arrowedLine(img, (x1, y1), (x2, y2), (0, 0, 0), 2, tipLength=0.3)


def resize_with_aspect(frame: np.ndarray, max_size: int = 1280) -> np.ndarray:
    """Resize image keeping aspect ratio."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_size:
        return frame
    
    scale = max_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h))