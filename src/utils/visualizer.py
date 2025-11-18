"""Visualization utility for drawing detections on frames."""

import time
from typing import List, Optional

import cv2
import numpy as np

from ..detectors.emotion_detector import EmotionResult
from ..detectors.object_detector import ObjectResult
from ..engine.recommendation_engine import Recommendation


class Visualizer:
    """
    Handles visualization of detection results on video frames.
    """

    # Color definitions (BGR format)
    COLORS = {
        "happy": (0, 255, 0),      # Green
        "sad": (255, 0, 0),        # Blue
        "angry": (0, 0, 255),      # Red
        "fear": (128, 0, 128),     # Purple
        "surprise": (0, 255, 255), # Yellow
        "disgust": (0, 128, 128),  # Olive
        "neutral": (128, 128, 128), # Gray
        "default": (255, 255, 255), # White
        "object": (255, 165, 0),    # Orange
        "recommendation": (0, 200, 200), # Cyan
    }

    def __init__(self, font_scale: float = 0.6):
        """
        Initialize the visualizer.

        Args:
            font_scale: Scale factor for text
        """
        self.font_scale = font_scale
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.thickness = 2

        # FPS calculation
        self._prev_time = time.time()
        self._fps = 0.0

    def draw_emotions(
        self,
        frame: np.ndarray,
        emotions: List[EmotionResult]
    ) -> np.ndarray:
        """
        Draw emotion detection results on frame.

        Args:
            frame: Input frame
            emotions: List of EmotionResult objects

        Returns:
            Frame with drawn annotations
        """
        for result in emotions:
            x, y, w, h = result.bbox
            emotion = result.emotion
            confidence = result.confidence

            # Get color for emotion
            color = self.COLORS.get(emotion.lower(), self.COLORS["default"])

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, self.thickness)

            # Draw label
            label = f"{emotion}: {confidence:.2f}"
            label_size = cv2.getTextSize(
                label, self.font, self.font_scale, self.thickness
            )[0]

            # Background for text
            cv2.rectangle(
                frame,
                (x, y - label_size[1] - 10),
                (x + label_size[0], y),
                color,
                -1
            )

            # Text
            cv2.putText(
                frame,
                label,
                (x, y - 5),
                self.font,
                self.font_scale,
                (0, 0, 0),
                self.thickness
            )

        return frame

    def draw_objects(
        self,
        frame: np.ndarray,
        objects: List[ObjectResult]
    ) -> np.ndarray:
        """
        Draw object detection results on frame.

        Args:
            frame: Input frame
            objects: List of ObjectResult objects

        Returns:
            Frame with drawn annotations
        """
        color = self.COLORS["object"]

        for result in objects:
            x1, y1, x2, y2 = result.bbox

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)

            # Draw label
            label = f"{result.label}: {result.confidence:.2f}"
            label_size = cv2.getTextSize(
                label, self.font, self.font_scale, self.thickness
            )[0]

            # Background for text
            cv2.rectangle(
                frame,
                (x1, y2),
                (x1 + label_size[0], y2 + label_size[1] + 10),
                color,
                -1
            )

            # Text
            cv2.putText(
                frame,
                label,
                (x1, y2 + label_size[1] + 5),
                self.font,
                self.font_scale,
                (0, 0, 0),
                self.thickness
            )

        return frame

    def draw_recommendation(
        self,
        frame: np.ndarray,
        recommendation: Optional[Recommendation]
    ) -> np.ndarray:
        """
        Draw recommendation on frame.

        Args:
            frame: Input frame
            recommendation: Recommendation object or None

        Returns:
            Frame with drawn recommendation
        """
        if not recommendation:
            return frame

        color = self.COLORS["recommendation"]
        h, w = frame.shape[:2]

        # Draw recommendation at bottom of frame
        text = recommendation.text

        # Word wrap for long text
        max_chars = 50
        if len(text) > max_chars:
            words = text.split()
            lines = []
            current_line = ""
            for word in words:
                if len(current_line) + len(word) + 1 <= max_chars:
                    current_line += " " + word if current_line else word
                else:
                    lines.append(current_line)
                    current_line = word
            if current_line:
                lines.append(current_line)
        else:
            lines = [text]

        # Draw background
        line_height = 25
        total_height = len(lines) * line_height + 20
        cv2.rectangle(
            frame,
            (0, h - total_height),
            (w, h),
            (0, 0, 0),
            -1
        )

        # Draw text lines
        for i, line in enumerate(lines):
            y_pos = h - total_height + 20 + i * line_height
            cv2.putText(
                frame,
                line,
                (10, y_pos),
                self.font,
                self.font_scale,
                color,
                self.thickness
            )

        return frame

    def draw_fps(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw FPS counter on frame.

        Args:
            frame: Input frame

        Returns:
            Frame with FPS counter
        """
        # Calculate FPS
        current_time = time.time()
        self._fps = 1.0 / (current_time - self._prev_time)
        self._prev_time = current_time

        # Draw FPS
        fps_text = f"FPS: {self._fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            (10, 30),
            self.font,
            self.font_scale,
            (0, 255, 0),
            self.thickness
        )

        return frame

    def draw_all(
        self,
        frame: np.ndarray,
        emotions: List[EmotionResult],
        objects: List[ObjectResult],
        recommendation: Optional[Recommendation],
        show_fps: bool = True,
        show_emotions: bool = True,
        show_objects: bool = True,
        show_recommendations: bool = True
    ) -> np.ndarray:
        """
        Draw all annotations on frame.

        Args:
            frame: Input frame
            emotions: Emotion detection results
            objects: Object detection results
            recommendation: Current recommendation
            show_fps: Whether to show FPS
            show_emotions: Whether to show emotions
            show_objects: Whether to show objects
            show_recommendations: Whether to show recommendations

        Returns:
            Fully annotated frame
        """
        if show_fps:
            frame = self.draw_fps(frame)

        if show_emotions:
            frame = self.draw_emotions(frame, emotions)

        if show_objects:
            frame = self.draw_objects(frame, objects)

        if show_recommendations:
            frame = self.draw_recommendation(frame, recommendation)

        return frame


# Factory function
def create_visualizer(config: dict) -> Visualizer:
    """
    Factory function to create a visualizer from config.

    Args:
        config: Configuration dictionary

    Returns:
        Configured Visualizer instance
    """
    return Visualizer(
        font_scale=config.get("font_scale", 0.6)
    )
