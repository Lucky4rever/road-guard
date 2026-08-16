#!/usr/bin/env python3
"""
Демо з реалістичними дорожніми знаками.
Генерує зображення, яке ближче до реальних умов,
з тінями, перспективою та шумом.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
from utils.helpers import generate_realistic_test_image
from services.photo_service import PhotoService


def main():
    print("🎨 Генерація реалістичного тестового зображення...")
    
    test_img = generate_realistic_test_image(1024, 768)
    test_path = "./test_road_realistic.jpg"
    cv2.imwrite(test_path, test_img)
    print(f"✅ Збережено: {test_path}")
    
    print("\n🔍 Запуск детекції + класифікації...")
    service = PhotoService()
    result = service.process(test_path, save=True, display=True, speak=True)
    
    print(f"\n📊 Результат:")
    print(f"   Знайдено: {result['signs_count']} знаків")
    for sign in result["signs"]:
        print(f"   • {sign['name']} (id={sign['id']}, conf={sign['classification_conf']})")
    
    print(f"\n📁 Результат: {result['output_path']}")


if __name__ == "__main__":
    main()