"""
Road sign detector - updated with classification.

Algorithm:
1. Detection (HSV + contours)
2. ROI extraction for each sign
3. Classification via template database comparison
4. Label with specific sign name
5. White contour + sign name in Ukrainian
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass, field
import yaml

from core.sign_database import SignDatabase, SignRecord
from core.classifier import SignClassifier

@dataclass
class DetectedSign:
    contour: np.ndarray
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    color: str
    shape: str
    area: float
    confidence: float
    sign_id: str = "unknown"
    sign_name: str = "Unknown sign"
    inner_pattern: str = "unknown"
    sign_record: Optional[SignRecord] = field(default=None, repr=False)
    classification_conf: float = 0.0


class RoadSignDetector:

    """Detector + classifier for road signs."""
    
    def __init__(self, config_path: str = "config.yaml", 
                 enable_classifier: bool = True):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        det_cfg = self.config["detector"]
        self.color_ranges = det_cfg["color_ranges"]
        self.min_area = det_cfg["min_area"]
        self.max_area = det_cfg["max_area"]
        self.min_aspect = det_cfg["min_aspect_ratio"]
        self.max_aspect = det_cfg["max_aspect_ratio"]
        self.epsilon_factor = det_cfg["epsilon_factor"]
        self.contour_color = tuple(det_cfg["contour_color"])
        self.contour_thickness = det_cfg["contour_thickness"]
        self.label_color = tuple(det_cfg["label_color"])
        self.label_font_scale = det_cfg["label_font_scale"]
        self.label_thickness = det_cfg["label_thickness"]
        
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # Database and classifier
        self.db = SignDatabase()
        self.classifier = SignClassifier(self.db, method="combined") if enable_classifier else None
        self.enable_classifier = enable_classifier
    
    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, List[DetectedSign]]:
        """
        Detect and classify road signs.
        
        Returns:
            (annotated_frame, list_of_detected_signs)
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detected_signs: List[DetectedSign] = []
        
        for color_name, ranges in self.color_ranges.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            
            for range_entry in ranges:
                lower = np.array(range_entry["hsv_lower"])
                upper = np.array(range_entry["hsv_upper"])
                mask |= cv2.inRange(hsv, lower, upper)
            
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if not (self.min_area <= area <= self.max_area):
                    continue
                
                epsilon = self.epsilon_factor * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                shape = self._classify_shape(approx)
                if shape is None:
                    continue
                
                x, y, w, h = cv2.boundingRect(approx)
                aspect = w / h if h > 0 else 0
                if not (self.min_aspect <= aspect <= self.max_aspect):
                    continue
                
                if not cv2.isContourConvex(approx) and len(approx) < 6:
                    continue
                
                center = (x + w // 2, y + h // 2)
                confidence = min(1.0, area / 10000)
                
                # === CLASSIFICATION ===
                sign_id = "unknown"
                sign_name = "Unknown sign"
                sign_record = None
                class_conf = 0.0

                inner_pattern = self._detect_inner_pattern(frame, (x, y, w, h))
                
                if self.classifier is not None and self.enable_classifier:
                    roi = self.classifier.extract_roi(frame, (x, y, w, h))
                    sign_id, class_conf = self.classifier.classify(
                        roi, sign_color=color_name, sign_shape=shape,
                        inner_pattern=inner_pattern
                    )
                    
                    # === POST-CLASSIFICATION CORRECTION ===
                    # If inner pattern clearly indicates a different sign, override
                    if inner_pattern == "diagonal_cross" and shape == "circle":
                        sign_id = "no_parking"
                        class_conf = max(class_conf, 0.95)
                    elif inner_pattern == "cross" and shape == "circle":
                        sign_id = "no_stopping"
                        class_conf = max(class_conf, 0.95)
                    elif inner_pattern == "horizontal_bar" and shape == "circle" and color_name == "red":
                        sign_id = "no_entry"
                        class_conf = max(class_conf, 0.95)
                    elif inner_pattern == "number" and shape == "circle" and color_name == "red":
                        # Keep classifier result (speed limit)
                        pass
                    elif inner_pattern in ("cross", "diagonal_cross") and sign_id == "stop":
                        # Red cross inside blue circle was misclassified as stop
                        if shape == "circle":
                            sign_id = "no_parking" if inner_pattern == "diagonal_cross" else "no_stopping"
                            class_conf = 0.95
                    
                    sign_record = self.db.get(sign_id)
                    if sign_record:
                        sign_name = sign_record.name_en

                sign = DetectedSign(
                    contour=approx, bbox=(x, y, w, h), center=center,
                    color=color_name, shape=shape, area=area, confidence=confidence,
                    sign_id=sign_id, sign_name=sign_name,
                    sign_record=sign_record, classification_conf=class_conf,
                    inner_pattern=inner_pattern
                )
                detected_signs.append(sign)
        
        detected_signs = self._non_max_suppression(detected_signs)
        
        annotated = frame.copy()
        for sign in detected_signs:
            annotated = self._draw_sign(annotated, sign)
        
        return annotated, detected_signs
    
    def _classify_shape(self, approx: np.ndarray) -> Optional[str]:
        vertices = len(approx)
        
        if vertices == 3:
            return "triangle"
        elif vertices == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect = w / h if h > 0 else 0
            if 0.8 <= aspect <= 1.2:
                return "square"
            else:
                return "rectangle"
        elif vertices == 8:
            return "octagon"
        elif vertices >= 6:
            area = cv2.contourArea(approx)
            (x, y), radius = cv2.minEnclosingCircle(approx)
            circle_area = np.pi * radius * radius
            if area / circle_area > 0.7:
                return "circle"
        
        return None
    
    def _non_max_suppression(self, signs: List[DetectedSign], 
                             overlap_thresh: float = 0.3) -> List[DetectedSign]:
        if not signs:
            return []
        
        signs = sorted(signs, key=lambda s: s.area, reverse=True)
        keep = []
        
        for sign in signs:
            x1, y1, w1, h1 = sign.bbox
            area1 = w1 * h1
            
            overlap = False
            for kept in keep:
                x2, y2, w2, h2 = kept.bbox
                xi = max(x1, x2)
                yi = max(y1, y2)
                wi = max(0, min(x1 + w1, x2 + w2) - xi)
                hi = max(0, min(y1 + h1, y2 + h2) - yi)
                inter = wi * hi
                union = area1 + (w2 * h2) - inter
                
                if union > 0 and inter / union > overlap_thresh:
                    overlap = True
                    break
            
            if not overlap:
                keep.append(sign)
        
        return keep
    
    def _draw_sign(self, frame: np.ndarray, sign: DetectedSign) -> np.ndarray:
        """Draw white contour and sign name."""
        # White contour
        cv2.drawContours(frame, [sign.contour], -1, self.contour_color, 
                         self.contour_thickness)
        
        # Sign name
        x, y, w, h = sign.bbox
        label_y = max(y - 10, 20)
        
        # Background for text readability
        label = sign.sign_name
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 
                                       self.label_font_scale, self.label_thickness)
        cv2.rectangle(frame, (x, label_y - th - 5), (x + tw, label_y + 5), 
                      (0, 0, 0), -1)
        
        cv2.putText(frame, label, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    self.label_font_scale, self.label_color, self.label_thickness)
        
        # Classification confidence + inner pattern
        info = f"{sign.classification_conf:.0%} | {sign.inner_pattern}"
        info_y = y + h + 20
        cv2.putText(frame, info, (x, info_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 1)
        
        return frame
    
    def get_sign_type(self, sign: DetectedSign) -> Tuple[str, str]:
        """Return type and TTS message."""
        if sign.sign_record:
            return sign.sign_id, self.db.get_tts_message(sign.sign_id)
        
        # Fallback
        c = sign.color
        s = sign.shape
        
        if c == "red" and s == "octagon":
            return "stop", "Attention, stop sign"
        elif c == "red" and s == "triangle":
            return "yield", "Attention, yield"
        elif c == "red" and s == "circle":
            return "no_entry", "Attention, no entry"
        elif c == "blue" and s == "circle" and sign.inner_pattern == "cross":
            return "no_stopping", "Attention, no stopping"
        elif c == "blue" and s == "circle" and sign.inner_pattern == "diagonal_cross":
            return "no_parking", "Attention, no parking"
        elif c == "blue" and s == "circle":
            return "mandatory", "Straight ahead"
        elif c == "yellow" and s == "triangle":
            return "warning", "Attention, warning"
        else:
            return "unknown", f"Attention, {sign.sign_name}"
        
    def _detect_inner_pattern(self, frame: np.ndarray, bbox: Tuple[int, ...]) -> str:
        """
        Analyze inner pattern: cross, diagonal cross, number, arrow, etc.
        """
        x, y, w, h = bbox
        h_frame, w_frame = frame.shape[:2]
        # Extract inner region (20% margin)
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        x1 = max(0, x + margin_x)
        y1 = max(0, y + margin_y)
        x2 = min(w_frame, x + w - margin_x)
        y2 = min(h_frame, y + h - margin_y)
        
        inner = frame[y1:y2, x1:x2]
        inner_hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        
        # Detect red cross (for no_stopping)
        red_mask = cv2.inRange(inner_hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        red_mask |= cv2.inRange(inner_hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
        
        red_pixels = cv2.countNonZero(red_mask)
        inner_area = inner.shape[0] * inner.shape[1]
        red_ratio = red_pixels / inner_area if inner_area > 0 else 0
        
        if red_ratio > 0.05:
            lines = cv2.HoughLinesP(red_mask, 1, np.pi/180, threshold=20, 
                                    minLineLength=min(inner.shape[:2])//3, 
                                    maxLineGap=10)
            if lines is not None and len(lines) >= 2:
                angles = []
                for line in lines:
                    x1l, y1l, x2l, y2l = line[0]
                    angle = np.arctan2(y2l - y1l, x2l - x1l) * 180 / np.pi
                    angles.append(abs(angle))
                
                has_horizontal = any(a < 30 or a > 150 for a in angles)
                has_vertical = any(60 < a < 120 for a in angles)
                has_diagonal = any(30 < a < 60 or 120 < a < 150 for a in angles)
                
                if has_horizontal and has_vertical and not has_diagonal:
                    return "cross"
                elif has_diagonal:
                    return "diagonal_cross"
                else:
                    return "cross"
        
        # Detect white horizontal bar (for no_entry)
        white_mask = cv2.inRange(inner_hsv, np.array([0, 0, 180]), np.array([180, 30, 255]))
        white_pixels = cv2.countNonZero(white_mask)
        white_ratio = white_pixels / inner_area if inner_area > 0 else 0
        
        if white_ratio > 0.1:
            horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (inner.shape[1]//2, 3))
            horizontal = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, horizontal_kernel)
            if cv2.countNonZero(horizontal) > 0:
                return "horizontal_bar"
        
        # Detect numbers (for speed limits)
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        digit_like = 0
        for cnt in contours:
            ca = cv2.contourArea(cnt)
            if 50 < ca < inner_area * 0.3:
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                aspect = cw / ch if ch > 0 else 0
                if 0.2 < aspect < 1.5:
                    digit_like += 1
        
        if digit_like >= 1:
            return "number"
        
        if white_ratio > 0.05:
            return "arrow"
        
        return "none"