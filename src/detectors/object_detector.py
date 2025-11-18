"""
Object Detection Module

Identifies objects in the camera frame using YOLO or similar models.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class ObjectResult:
    """Container for object detection results."""

    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    class_id: int


class BaseObjectDetector(ABC):
    """Abstract base class for object detectors."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[ObjectResult]:
        """
        Detect objects in the given frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            List of ObjectResult objects for each detected object
        """
        pass

    @abstractmethod
    def load_model(self) -> None:
        """Load the object detection model."""
        pass


class ObjectDetector(BaseObjectDetector):
    """
    Main object detector implementation using YOLO.

    TODO: Implement actual object detection using ultralytics YOLOv8
    """

    def __init__(
        self,
        model_name: str = "yolov8n",
        confidence_threshold: float = 0.5,
        classes: Optional[List[int]] = None
    ):
        """
        Initialize the object detector.

        Args:
            model_name: YOLO model variant (yolov8n, yolov8s, yolov8m, etc.)
            confidence_threshold: Minimum confidence for detection
            classes: List of class IDs to detect (None for all)
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.classes = classes
        self.model = None
        self._is_loaded = False

    def load_model(self) -> None:
        """
        Load the YOLO model.

        TODO: Implement model loading
        - from ultralytics import YOLO
        - self.model = YOLO(f'{self.model_name}.pt')
        """
        print(f"Loading object detection model: {self.model_name}")

        # TODO: Uncomment when ultralytics is installed
        # from ultralytics import YOLO
        # self.model = YOLO(f'{self.model_name}.pt')

        self._is_loaded = True
        print("Object detection model loaded successfully")

    def detect(self, frame: np.ndarray) -> List[ObjectResult]:
        """
        Detect objects in the given frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            List of ObjectResult objects for each detected object

        TODO: Implement actual detection logic
        """
        if not self._is_loaded:
            self.load_model()

        results = []

        # TODO: Implement actual object detection
        # Example for YOLOv8:
        # predictions = self.model(frame, conf=self.confidence_threshold)
        # for result in predictions:
        #     boxes = result.boxes
        #     for box in boxes:
        #         cls_id = int(box.cls[0])
        #         conf = float(box.conf[0])
        #         xyxy = box.xyxy[0].tolist()
        #         label = result.names[cls_id]
        #
        #         if self.classes is None or cls_id in self.classes:
        #             results.append(ObjectResult(
        #                 label=label,
        #                 confidence=conf,
        #                 bbox=tuple(map(int, xyxy)),
        #                 class_id=cls_id
        #             ))

        # Placeholder: Return empty list
        return results

    def get_detected_labels(self, results: List[ObjectResult]) -> List[str]:
        """
        Get unique labels from detection results.

        Args:
            results: List of ObjectResult objects

        Returns:
            List of unique object labels
        """
        return list(set(r.label for r in results))

    def filter_by_confidence(
        self,
        results: List[ObjectResult],
        min_confidence: float
    ) -> List[ObjectResult]:
        """
        Filter results by minimum confidence.

        Args:
            results: List of ObjectResult objects
            min_confidence: Minimum confidence threshold

        Returns:
            Filtered list of ObjectResult objects
        """
        return [r for r in results if r.confidence >= min_confidence]


# COCO class names for reference
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]


# Factory function for creating detectors
def create_object_detector(config: dict) -> ObjectDetector:
    """
    Factory function to create an object detector from config.

    Args:
        config: Configuration dictionary

    Returns:
        Configured ObjectDetector instance
    """
    return ObjectDetector(
        model_name=config.get("model", "yolov8n"),
        confidence_threshold=config.get("confidence_threshold", 0.5),
        classes=config.get("classes", None)
    )
