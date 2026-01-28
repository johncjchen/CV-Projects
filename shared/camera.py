"""Camera utilities for CV Projects."""

import cv2
import time
from typing import Optional, Tuple


class Camera:
    """Wrapper for OpenCV camera with robust error handling."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap: Optional[cv2.VideoCapture] = None
        self.last_frame_time = time.time()
        self.fps = 0.0

    def start(self) -> bool:
        """Start the camera capture."""
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"Error: Could not open camera {self.camera_index}")
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        # Warm up camera
        for _ in range(5):
            self.cap.read()

        return True

    def read(self) -> Tuple[bool, Optional[any]]:
        """Read a frame from the camera."""
        if self.cap is None:
            return False, None

        ret, frame = self.cap.read()

        if ret:
            # Calculate FPS
            current_time = time.time()
            self.fps = 1.0 / (current_time - self.last_frame_time + 1e-6)
            self.last_frame_time = current_time

        return ret, frame

    def get_fps(self) -> float:
        """Get current FPS."""
        return self.fps

    def stop(self):
        """Stop the camera capture."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def get_screen_resolution() -> Tuple[int, int]:
    """Get screen resolution. Falls back to common resolution if unavailable."""
    try:
        import subprocess
        output = subprocess.check_output(['xrandr']).decode('utf-8')
        for line in output.split('\n'):
            if '*' in line:
                resolution = line.split()[0]
                width, height = map(int, resolution.split('x'))
                return width, height
    except Exception:
        pass

    # Fallback
    return 1920, 1080
