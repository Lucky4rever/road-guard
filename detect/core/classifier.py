"""
Road sign classifier.

Supports three methods:
1. ORB Feature Matching - compare with templates via keypoints
2. Histogram + Template Matching - color histogram + template comparison
3. YOLOv8 (optional) - if ultralytics is installed

Extracts ROI for each sign and compares with database.
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from pathlib import Path
import warnings

from core.sign_database import SignDatabase, SignRecord


class SignClassifier:
    """Road sign classifier via template comparison."""
    
    def __init__(self, db: SignDatabase, method: str = "combined"):
        self.db = db
        self.method = method
        
        self.orb = cv2.ORB_create(nfeatures=500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        self._templates: Dict[str, np.ndarray] = {}
        self._orb_desc: Dict[str, np.ndarray] = {}
        
        self._load_templates()
        
        self.yolo_model = None
        if method == "yolo":
            self._init_yolo()
    
    def _load_templates(self):
        for sign_id, path in self.db.get_all_templates():
            p = Path(path)
            if p.exists():
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    self._templates[sign_id] = img
                    kp, desc = self.orb.detectAndCompute(img, None)
                    if desc is not None:
                        self._orb_desc[sign_id] = desc
            else:
                self._generate_template(sign_id, p)
    
    def _generate_template(self, sign_id: str, path: Path):
        sign = self.db.get(sign_id)
        if not sign:
            return
        
        size = 128
        img = np.zeros((size, size, 3), dtype=np.uint8)
        
        color_map = {
            "red": (0, 0, 200), "blue": (200, 100, 0),
            "yellow": (0, 200, 200), "white": (255, 255, 255),
            "black": (30, 30, 30)
        }
        bg = color_map.get(sign.color_primary, (128, 128, 128))
        sec = color_map.get(sign.color_secondary, (255, 255, 255))
        
        cx, cy = size // 2, size // 2
        
        if sign.shape == "octagon":
            points = []
            for i in range(8):
                angle = i * np.pi / 4 - np.pi / 8
                x = int(cx + (size//2 - 5) * np.cos(angle))
                y = int(cy + (size//2 - 5) * np.sin(angle))
                points.append([x, y])
            pts = np.array(points, np.int32)
            cv2.fillPoly(img, [pts], bg)
            cv2.polylines(img, [pts], True, sec, 3)
        
        elif sign.shape == "circle":
            cv2.circle(img, (cx, cy), size//2 - 5, bg, -1)
            cv2.circle(img, (cx, cy), size//2 - 5, sec, 3)
            if sign.color_primary == "red":
                cv2.circle(img, (cx, cy), size//2 - 12, sec, 2)
        
        elif sign.shape == "triangle":
            pts = np.array([
                [cx, 10], [10, size - 10], [size - 10, size - 10]
            ], np.int32)
            cv2.fillPoly(img, [pts], bg)
            cv2.polylines(img, [pts], True, sec, 3)
        
        elif sign.shape in ("square", "rectangle"):
            cv2.rectangle(img, (10, 10), (size - 10, size - 10), bg, -1)
            cv2.rectangle(img, (10, 10), (size - 10, size - 10), sec, 3)
        
        text = sign.name[:8]
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(text, font, 0.4, 1)
        tx = (size - tw) // 2
        ty = cy + th // 2
        text_color = sec if sign.color_primary != "white" else (0, 0, 0)
        cv2.putText(img, text, (tx, ty), font, 0.4, text_color, 1)
        
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self._templates[sign_id] = gray
        kp, desc = self.orb.detectAndCompute(gray, None)
        if desc is not None:
            self._orb_desc[sign_id] = desc
    
    def _init_yolo(self):
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO("yolov8n.pt")
            print("[Classifier] YOLOv8 loaded")
        except ImportError:
            warnings.warn("ultralytics not installed. YOLO unavailable.")
            self.method = "combined"
    
    def classify(self, roi: np.ndarray, sign_color: str = "", 
                 sign_shape: str = "", inner_pattern: str = "") -> Tuple[str, float]:
        """
        Classify extracted sign. Inner pattern has HIGH priority.
        
        If inner_pattern is detected with high confidence, use it directly
        to select the sign from database, bypassing template matching.
        """
        if roi is None or roi.size == 0:
            return "unknown", 0.0
        
        if self.method == "yolo" and self.yolo_model is not None:
            return self._classify_yolo(roi)
        
        # === PRIORITY 1: Inner pattern direct match ===
        # If we have a strong inner pattern match, use it directly
        if inner_pattern and inner_pattern != "unknown" and inner_pattern != "none":
            pattern_matches = self._match_by_pattern(sign_color, sign_shape, inner_pattern)
            if pattern_matches:
                best_id, best_conf = pattern_matches[0]
                if best_conf > 0.7:  # High confidence threshold
                    return best_id, best_conf
        
        # === PRIORITY 2: Template matching for remaining candidates ===
        # For cross/diagonal_cross on circles, search blue signs regardless of detected color
        search_color = sign_color
        if inner_pattern in ("cross", "diagonal_cross") and sign_shape == "circle":
            search_color = "blue"
        
        candidates = self.db.get_by_shape_color(sign_shape, search_color)
        if not candidates:
            candidates = self.db.list_all()
        
        # Filter by inner pattern if available
        if inner_pattern and inner_pattern != "unknown":
            pattern_candidates = self.db.get_by_inner_pattern(inner_pattern)
            if pattern_candidates:
                pattern_ids = {c.id for c in pattern_candidates}
                candidates = [c for c in candidates if c.id in pattern_ids]
        
        candidate_ids = [c.id for c in candidates] if candidates else [c.id for c in self.db.list_all()]
        
        scores = {}
        
        if self.method in ("orb", "combined"):
            orb_scores = self._match_orb(roi, candidate_ids)
            for sid, sc in orb_scores.items():
                scores[sid] = scores.get(sid, 0) + sc * 0.5
        
        if self.method in ("hist", "combined"):
            hist_scores = self._match_histogram(roi, candidate_ids)
            for sid, sc in hist_scores.items():
                scores[sid] = scores.get(sid, 0) + sc * 0.3
        
        if self.method in ("template", "combined"):
            tmpl_scores = self._match_template(roi, candidate_ids)
            for sid, sc in tmpl_scores.items():
                scores[sid] = scores.get(sid, 0) + sc * 0.2
        
        if not scores:
            return "unknown", 0.0
        
        best_id = max(scores, key=scores.get)
        best_score = scores[best_id]
        confidence = min(1.0, best_score)
        
        return best_id, confidence

    def _match_orb(self, roi: np.ndarray, candidate_ids: List[str]) -> Dict[str, float]:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128))
        
        kp, desc = self.orb.detectAndCompute(gray, None)
        if desc is None or len(kp) < 5:
            return {}
        
        scores = {}
        for sid in candidate_ids:
            if sid not in self._orb_desc:
                continue
            
            tmpl_desc = self._orb_desc[sid]
            matches = self.bf.match(desc, tmpl_desc)
            matches = sorted(matches, key=lambda x: x.distance)
            
            if len(matches) > 5:
                avg_dist = np.mean([m.distance for m in matches[:10]])
                score = max(0, 1.0 - avg_dist / 50.0)
                scores[sid] = score
        
        return scores
    
    def _match_by_pattern(self, sign_color: str, sign_shape: str, 
                           inner_pattern: str) -> List[Tuple[str, float]]:
        """
        Direct pattern matching - returns sorted list of (sign_id, confidence).
        High confidence for exact pattern matches.
        
        For cross/diagonal_cross patterns on circles, the sign is typically
        blue with red cross, regardless of which color HSV detected first.
        """
        matches = []
        
        # Special case: cross/diagonal_cross inside circle = blue sign
        search_colors = [sign_color]
        if inner_pattern in ("cross", "diagonal_cross") and sign_shape == "circle":
            search_colors = ["blue", "red"]  # Search both blue and red signs
        
        for sign in self.db.list_all():
            if sign.shape != sign_shape:
                continue
            if sign.color_primary not in search_colors:
                continue
            if sign.inner_pattern != inner_pattern:
                continue
            
            # Exact match - very high confidence
            matches.append((sign.id, 0.95))
        
        # Sort by confidence descending
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches
    
    def _match_histogram(self, roi: np.ndarray, candidate_ids: List[str]) -> Dict[str, float]:
        roi = cv2.resize(roi, (128, 128))
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        hist_roi = cv2.calcHist([roi_hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist_roi, hist_roi)
        
        scores = {}
        for sid in candidate_ids:
            if sid not in self._templates:
                continue
            
            tmpl = self._templates[sid]
            tmpl_color = cv2.cvtColor(cv2.cvtColor(tmpl, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2HSV)
            hist_tmpl = cv2.calcHist([tmpl_color], [0, 1], None, [30, 32], [0, 180, 0, 256])
            cv2.normalize(hist_tmpl, hist_tmpl)
            
            score = cv2.compareHist(hist_roi, hist_tmpl, cv2.HISTCMP_CORREL)
            scores[sid] = max(0, score)
        
        return scores
    
    def _match_template(self, roi: np.ndarray, candidate_ids: List[str]) -> Dict[str, float]:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128))
        
        scores = {}
        for sid in candidate_ids:
            if sid not in self._templates:
                continue
            
            tmpl = cv2.resize(self._templates[sid], (128, 128))
            result = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            scores[sid] = max(0, max_val)
        
        return scores
    
    def _classify_yolo(self, roi: np.ndarray) -> Tuple[str, float]:
        results = self.yolo_model(roi, verbose=False)
        if not results or len(results) == 0:
            return "unknown", 0.0
        
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return "unknown", 0.0
        
        best = boxes[0]
        conf = float(best.conf)
        cls_id = int(best.cls)
        return f"yolo_class_{cls_id}", conf
    
    def extract_roi(self, frame: np.ndarray, bbox: Tuple[int, ...], 
                    padding: int = 10) -> np.ndarray:
        x, y, w, h = bbox
        h_frame, w_frame = frame.shape[:2]
        
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w_frame, x + w + padding)
        y2 = min(h_frame, y + h + padding)
        
        roi = frame[y1:y2, x1:x2]
        
        if roi.size > 0:
            roi = cv2.resize(roi, (128, 128))
        
        return roi