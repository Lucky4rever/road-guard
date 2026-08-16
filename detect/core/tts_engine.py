"""
Text-to-Speech module for driver voice alerts.
Uses pyttsx3 (offline, no internet needed).
Integrated with SignDatabase for correct messages.
"""
import pyttsx3
import threading
import time
from typing import Optional

from core.sign_database import SignDatabase


class TTSEngine:
    """Text-to-speech engine with cooldown to avoid spamming driver."""
    
    def __init__(self, rate: int = 180, volume: float = 1.0, 
                 cooldown_seconds: float = 3.0, enabled: bool = True):
        self.enabled = enabled
        self.cooldown_seconds = cooldown_seconds
        self._last_spoken_time = 0.0
        self._last_message = ""
        self._lock = threading.Lock()
        
        self.db = SignDatabase()
        
        if not self.enabled:
            return
            
        try:
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', rate)
            self.engine.setProperty('volume', volume)
            
            voices = self.engine.getProperty('voices')
            for voice in voices:
                if 'ukr' in voice.name.lower() or 'ukrainian' in voice.name.lower():
                    self.engine.setProperty('voice', voice.id)
                    break
        except Exception as e:
            print(f"[TTS] Warning: failed to init TTS: {e}")
            self.enabled = False
    
    def speak(self, message: str, force: bool = False) -> None:
        if not self.enabled or not message:
            return
            
        with self._lock:
            now = time.time()
            
            if not force:
                if message == self._last_message and \
                   (now - self._last_spoken_time) < self.cooldown_seconds:
                    return
                if (now - self._last_spoken_time) < 0.5:
                    return
                    
            self._last_spoken_time = now
            self._last_message = message
        
        thread = threading.Thread(target=self._do_speak, args=(message,), daemon=True)
        thread.start()
    
    def _do_speak(self, message: str) -> None:
        try:
            self.engine.say(message)
            self.engine.runAndWait()
        except Exception as e:
            print(f"[TTS] Speech error: {e}")
    
    def announce_sign(self, sign_id: str) -> None:
        """Announce sign by its ID from database."""
        message = self.db.get_tts_message(sign_id)
        self.speak(message)
    
    def announce_custom(self, text: str) -> None:
        """Announce custom text."""
        self.speak(text)