"""
Road sign database.
Loads YAML table with descriptions, categories, and template paths.
"""
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class SignRecord:
    """Road sign record."""
    id: str
    name_en: str
    name_uk: str
    category: str
    shape: str
    color_primary: str
    color_secondary: str
    description: str
    priority: int
    template_path: Optional[str] = None
    inner_pattern: Optional[str] = None  # "cross", "arrow", "number", "none"
    border_color: Optional[str] = None


class SignDatabase:
    """Road sign database with table."""
    
    def __init__(self, db_path: str = "assets/signs/database/signs.yaml"):
        self.db_path = Path(db_path)
        self.signs: Dict[str, SignRecord] = {}
        self._load()
    
    def _load(self):
        if not self.db_path.exists():
            self._create_default_database()
        
        with open(self.db_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        for sign_data in data.get("signs", []):
            record = SignRecord(**sign_data)
            self.signs[record.id] = record
    
    def _create_default_database(self):
        default_data = {
            "signs": [
                {
                    "id": "stop",
                    "name": "Stop",
                    "category": "prohibitory",
                    "shape": "octagon",
                    "color_primary": "red",
                    "color_secondary": "white",
                    "description": "Stop before intersection",
                    "priority": 1,
                    "template_path": "assets/signs/templates/stop.png"
                },
                {
                    "id": "yield",
                    "name": "Yield",
                    "category": "warning",
                    "shape": "triangle",
                    "color_primary": "red",
                    "color_secondary": "white",
                    "description": "Give way",
                    "priority": 2,
                    "template_path": "assets/signs/templates/yield.png"
                },
                {
                    "id": "speed_60",
                    "name": "Speed limit 60",
                    "category": "prohibitory",
                    "shape": "circle",
                    "color_primary": "red",
                    "color_secondary": "white",
                    "description": "Maximum speed 60 km/h",
                    "priority": 3,
                    "template_path": "assets/signs/templates/speed_60.png"
                },
                {
                    "id": "speed_90",
                    "name": "Speed limit 90",
                    "category": "prohibitory",
                    "shape": "circle",
                    "color_primary": "red",
                    "color_secondary": "white",
                    "description": "Maximum speed 90 km/h",
                    "priority": 3,
                    "template_path": "assets/signs/templates/speed_90.png"
                },
                {
                    "id": "no_entry",
                    "name": "No entry",
                    "category": "prohibitory",
                    "shape": "circle",
                    "color_primary": "red",
                    "color_secondary": "white",
                    "description": "No vehicle entry",
                    "priority": 1,
                    "template_path": "assets/signs/templates/no_entry.png"
                },
                {
                    "id": "pedestrian_crossing",
                    "name": "Pedestrian crossing",
                    "category": "warning",
                    "shape": "triangle",
                    "color_primary": "yellow",
                    "color_secondary": "black",
                    "description": "Pedestrian crossing ahead",
                    "priority": 1,
                    "template_path": "assets/signs/templates/pedestrian_crossing.png"
                },
                {
                    "id": "mandatory_straight",
                    "name": "Straight ahead only",
                    "category": "mandatory",
                    "shape": "circle",
                    "color_primary": "blue",
                    "color_secondary": "white",
                    "description": "Mandatory direction straight",
                    "priority": 4,
                    "template_path": "assets/signs/templates/mandatory_straight.png"
                },
                {
                    "id": "children",
                    "name": "Children",
                    "category": "warning",
                    "shape": "triangle",
                    "color_primary": "yellow",
                    "color_secondary": "black",
                    "description": "Children on road",
                    "priority": 1,
                    "template_path": "assets/signs/templates/children.png"
                },
                {
                    "id": "roundabout",
                    "name": "Roundabout",
                    "category": "warning",
                    "shape": "triangle",
                    "color_primary": "yellow",
                    "color_secondary": "black",
                    "description": "Roundabout ahead",
                    "priority": 2,
                    "template_path": "assets/signs/templates/roundabout.png"
                },
                {
                    "id": "parking",
                    "name": "Parking",
                    "category": "informative",
                    "shape": "square",
                    "color_primary": "blue",
                    "color_secondary": "white",
                    "description": "Parking area",
                    "priority": 5,
                    "template_path": "assets/signs/templates/parking.png"
                },
                {
                    "id": "no_stopping",
                    "name": "No stopping",
                    "category": "prohibitory",
                    "shape": "circle",
                    "color_primary": "blue",
                    "color_secondary": "red",
                    "description": "Stopping and parking prohibited",
                    "priority": 2,
                    "template_path": "assets/signs/templates/no_stopping.png",
                    "inner_pattern": "cross",
                    "border_color": "red"
                },
                {
                    "id": "no_parking",
                    "name": "No parking",
                    "category": "prohibitory",
                    "shape": "circle",
                    "color_primary": "blue",
                    "color_secondary": "red",
                    "description": "Parking prohibited",
                    "priority": 3,
                    "template_path": "assets/signs/templates/no_parking.png",
                    "inner_pattern": "diagonal_cross",
                    "border_color": "red"
                }
            ]
        }
        
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.db_path, "w", encoding="utf-8") as f:
            yaml.dump(default_data, f, allow_unicode=True, sort_keys=False)
    
    def get(self, sign_id: str) -> Optional[SignRecord]:
        return self.signs.get(sign_id)
    
    def get_by_shape_color(self, shape: str, color: str) -> List[SignRecord]:
        return [
            s for s in self.signs.values()
            if s.shape == shape and s.color_primary == color
        ]
    
    def get_by_inner_pattern(self, pattern: str) -> List[SignRecord]:
        """Get signs by inner pattern (cross, arrow, number, etc.)."""
        return [
            s for s in self.signs.values()
            if s.inner_pattern == pattern
        ]
    
    def get_all_templates(self) -> List[Tuple[str, str]]:
        return [
            (s.id, s.template_path)
            for s in self.signs.values()
            if s.template_path
        ]
    
    def get_tts_message(self, sign_id: str) -> str:
        sign = self.signs.get(sign_id)
        if not sign:
            return "Unknown sign"
        
        priority_messages = {
            1: f"Attention! {sign.name_en}",
            2: f"Warning, {sign.name_en}",
            3: f"{sign.name_en}",
            4: f"{sign.name_en}",
            5: f"{sign.name_en}",
        }
        return priority_messages.get(sign.priority, sign.name_en)
    
    def list_all(self) -> List[SignRecord]:
        return list(self.signs.values())