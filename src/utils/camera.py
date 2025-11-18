"""Camera handling utility."""

from typing import Optional, Tuple

import cv2
import numpy as np


class Camera:
    """
    Camera handler for capturing video frames.

    Provides a clean interface for webcam access with configuration options.
    """

    def __init__(
        self,
        device_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30
    ):
        """
        Initialize the camera handler.

        Args:
            device_id: Camera device ID (0 for default webcam)
            width: Frame width
            height: Frame height
            fps: Target frames per second
        """
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_opened = False

    def open(self) -> bool:
        """
        Open the camera.

        Returns:
            True if camera opened successfully, False otherwise
        """
        self._cap = cv2.VideoCapture(self.device_id)

        if not self._cap.isOpened():
            print(f"Error: Could not open camera {self.device_id}")
            return False

        # Set camera properties
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        self._is_opened = True
        print(f"Camera {self.device_id} opened successfully")
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from the camera.

        Returns:
            Tuple of (success, frame) where frame is BGR numpy array
        """
        if not self._is_opened or self._cap is None:
            return False, None

        ret, frame = self._cap.read()
        return ret, frame

    def release(self) -> None:
        """Release the camera."""
        if self._cap is not None:
            self._cap.release()
            self._is_opened = False
            print("Camera released")

    def is_opened(self) -> bool:
        """Check if camera is opened."""
        return self._is_opened

    def get_frame_size(self) -> Tuple[int, int]:
        """
        Get actual frame size.

        Returns:
            Tuple of (width, height)
        """
        if self._cap is None:
            return self.width, self.height

        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    def __enter__(self):
        """Context manager entry."""
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()


# Factory function
def create_camera(config: dict) -> Camera:
    """
    Factory function to create a camera from config.

    Args:
        config: Configuration dictionary

    Returns:
        Configured Camera instance
    """
    return Camera(
        device_id=config.get("device_id", 0),
        width=config.get("width", 640),
        height=config.get("height", 480),
        fps=config.get("fps", 30)
    )
