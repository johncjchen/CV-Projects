"""Overlay utilities for displaying information on screen."""

import cv2
import numpy as np
from typing import Tuple, Optional


class OverlayWindow:
    """Creates a persistent overlay-style window."""

    def __init__(self, name: str, width: int = 200, height: int = 80,
                 position: Tuple[int, int] = (10, 10)):
        self.name = name
        self.width = width
        self.height = height
        self.position = position
        self.bg_color = (30, 30, 30)
        self.text_color = (255, 255, 255)
        self.accent_color = (0, 200, 100)

    def create(self):
        """Create the overlay window."""
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(self.name, self.width, self.height)
        cv2.moveWindow(self.name, self.position[0], self.position[1])
        # Try to set always on top (may not work on all systems)
        try:
            cv2.setWindowProperty(self.name, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass

    def update(self, text_lines: list, highlight_value: Optional[str] = None):
        """Update the overlay with text."""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:] = self.bg_color

        # Draw border
        cv2.rectangle(img, (0, 0), (self.width - 1, self.height - 1),
                      self.accent_color, 2)

        y_offset = 25
        for i, line in enumerate(text_lines):
            color = self.accent_color if highlight_value and line.endswith(highlight_value) else self.text_color
            cv2.putText(img, line, (10, y_offset + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        cv2.imshow(self.name, img)

    def destroy(self):
        """Destroy the overlay window."""
        cv2.destroyWindow(self.name)


def draw_text_with_background(img, text: str, position: Tuple[int, int],
                               font_scale: float = 0.7, thickness: int = 2,
                               text_color: Tuple[int, int, int] = (255, 255, 255),
                               bg_color: Tuple[int, int, int] = (0, 0, 0),
                               padding: int = 5):
    """Draw text with a background rectangle for better visibility."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x, y = position
    # Draw background rectangle
    cv2.rectangle(img,
                  (x - padding, y - text_height - padding),
                  (x + text_width + padding, y + baseline + padding),
                  bg_color, -1)

    # Draw text
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness)

    return text_height + baseline + 2 * padding
