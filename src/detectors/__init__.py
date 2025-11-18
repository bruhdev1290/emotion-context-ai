"""Detection modules for emotion and object recognition."""

from .emotion_detector import EmotionDetector
from .object_detector import ObjectDetector
from .eye_state_detector import EyeStateDetector

__all__ = ["EmotionDetector", "ObjectDetector", "EyeStateDetector"]
