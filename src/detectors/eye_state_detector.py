"""
Eye State Detection Module

Detects probable eye closure using OpenCV Haar cascades to trigger
contextual recommendations (e.g., suggest a short rest).

This is a lightweight heuristic: if faces are detected but eyes are not
detected for N consecutive frames, we consider the subject drowsy.
"""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class EyeStateResult:
    """Container for eye state detection results."""

    drowsy: bool
    face_bboxes: List[Tuple[int, int, int, int]]
    eye_bboxes: List[Tuple[int, int, int, int]]


class EyeStateDetector:
    """
    Simple eye-state detector using Haar cascades.

    Heuristic: if at least one face is detected but no eyes are detected
    for `closed_threshold_frames` consecutive frames, flag as drowsy.
    """

    def __init__(
        self,
        closed_threshold_frames: int = 15,  # ~0.5s at 30 FPS
        min_face_size: Tuple[int, int] = (60, 60),
    ) -> None:
        self.closed_threshold_frames = closed_threshold_frames
        self.min_face_size = min_face_size
        self._face_cascade = None
        self._eye_cascade = None
        self._consecutive_closed = 0
        self._loaded = False

    def load_model(self) -> None:
        """Load Haar cascades from OpenCV data directory."""
        face_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        eye_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
        self._face_cascade = cv2.CascadeClassifier(face_path)
        self._eye_cascade = cv2.CascadeClassifier(eye_path)
        if self._face_cascade.empty() or self._eye_cascade.empty():
            raise RuntimeError("Failed to load Haar cascades for face/eye detection")
        self._loaded = True

    def detect(self, frame: np.ndarray) -> EyeStateResult:
        """
        Detect eye closure state on the given frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            EyeStateResult with drowsy flag and debug bboxes
        """
        if not self._loaded:
            self.load_model()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=self.min_face_size,
        )

        eye_bboxes: List[Tuple[int, int, int, int]] = []

        eyes_detected = 0
        for (x, y, w, h) in faces:
            roi_gray = gray[y : y + h, x : x + w]
            eyes = self._eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.1,
                minNeighbors=5,
                flags=cv2.CASCADE_SCALE_IMAGE,
                minSize=(15, 15),
            )
            for (ex, ey, ew, eh) in eyes:
                eye_bboxes.append((x + ex, y + ey, ew, eh))
            eyes_detected += len(eyes)

        if len(faces) > 0 and eyes_detected == 0:
            self._consecutive_closed += 1
        else:
            self._consecutive_closed = 0

        drowsy = self._consecutive_closed >= self.closed_threshold_frames

        # Convert faces to list of tuples for consistency
        face_bboxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

        return EyeStateResult(drowsy=drowsy, face_bboxes=face_bboxes, eye_bboxes=eye_bboxes)
