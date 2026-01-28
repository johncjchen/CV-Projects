"""
Boids Renderer

Renders boids as fish-like shapes with trails, shadows, and effects.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from collections import deque
import math


class FishRenderer:
    """Renders boids as stylized fish with various visual effects."""

    def __init__(self, enable_trails: bool = True, enable_shadows: bool = True,
                 fish_style: str = "koi"):
        """
        Initialize the fish renderer.

        Args:
            enable_trails: Draw motion trails behind fish
            enable_shadows: Draw shadows under fish
            fish_style: "koi", "tropical", "simple", or "bird"
        """
        self.enable_trails = enable_trails
        self.enable_shadows = enable_shadows
        self.fish_style = fish_style

        # Trail history for each boid (by index)
        self.trails: dict = {}
        self.max_trail_length = 15

        # Base fish size
        self.base_length = 20
        self.base_width = 8

    def _hsv_to_bgr(self, h: float, s: float, v: float) -> Tuple[int, int, int]:
        """Convert HSV (h: 0-360, s: 0-1, v: 0-1) to BGR."""
        h = h % 360
        c = v * s
        x = c * (1 - abs((h / 60) % 2 - 1))
        m = v - c

        if h < 60:
            r, g, b = c, x, 0
        elif h < 120:
            r, g, b = x, c, 0
        elif h < 180:
            r, g, b = 0, c, x
        elif h < 240:
            r, g, b = 0, x, c
        elif h < 300:
            r, g, b = x, 0, c
        else:
            r, g, b = c, 0, x

        return (int((b + m) * 255), int((g + m) * 255), int((r + m) * 255))

    def _get_fish_color(self, hue: float, speed: float) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """Get body and fin colors based on fish style and properties."""
        if self.fish_style == "koi":
            # Orange/red/white koi colors
            body_hue = 15 + hue * 0.5  # Orange to red range
            body_color = self._hsv_to_bgr(body_hue, 0.9, 1.0)
            fin_color = self._hsv_to_bgr(body_hue - 10, 0.7, 0.9)

        elif self.fish_style == "tropical":
            # Vibrant tropical colors
            body_hue = hue * 6  # Full spectrum
            body_color = self._hsv_to_bgr(body_hue, 1.0, 1.0)
            fin_color = self._hsv_to_bgr(body_hue + 30, 0.8, 0.9)

        elif self.fish_style == "bird":
            # Bird colors - darker, more muted
            body_hue = 200 + hue  # Blues and grays
            body_color = self._hsv_to_bgr(body_hue, 0.3, 0.4)
            fin_color = self._hsv_to_bgr(body_hue, 0.2, 0.3)

        else:  # simple
            body_color = self._hsv_to_bgr(hue * 3, 0.8, 0.9)
            fin_color = self._hsv_to_bgr(hue * 3, 0.6, 0.7)

        return body_color, fin_color

    def _draw_fish(self, img: np.ndarray, x: float, y: float, angle: float,
                   size: float, body_color: Tuple, fin_color: Tuple, speed: float):
        """Draw a single fish at the given position and angle."""
        length = self.base_length * size
        width = self.base_width * size

        # Fish body points (ellipse-ish shape pointing right, then rotated)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        # Tail wiggle based on position (creates swimming motion)
        wiggle = math.sin(x * 0.1 + y * 0.1) * 0.3

        # Body (main ellipse)
        body_pts = []
        for i in range(12):
            t = i / 12 * 2 * math.pi
            # Tapered ellipse shape
            px = math.cos(t) * length * 0.5
            py = math.sin(t) * width * 0.5 * (1 - 0.3 * abs(math.cos(t)))

            # Rotate
            rx = px * cos_a - py * sin_a + x
            ry = px * sin_a + py * cos_a + y
            body_pts.append([int(rx), int(ry)])

        body_pts = np.array(body_pts, dtype=np.int32)
        cv2.fillPoly(img, [body_pts], body_color)

        # Tail (triangle)
        tail_length = length * 0.6
        tail_width = width * 0.8
        tail_angle = angle + math.pi + wiggle  # Point backwards with wiggle

        tail_tip_x = x - cos_a * length * 0.4 + math.cos(tail_angle) * tail_length
        tail_tip_y = y - sin_a * length * 0.4 + math.sin(tail_angle) * tail_length

        tail_base1_x = x - cos_a * length * 0.3 - sin_a * tail_width * 0.3
        tail_base1_y = y - sin_a * length * 0.3 + cos_a * tail_width * 0.3
        tail_base2_x = x - cos_a * length * 0.3 + sin_a * tail_width * 0.3
        tail_base2_y = y - sin_a * length * 0.3 - cos_a * tail_width * 0.3

        tail_pts = np.array([
            [int(tail_base1_x), int(tail_base1_y)],
            [int(tail_tip_x), int(tail_tip_y)],
            [int(tail_base2_x), int(tail_base2_y)]
        ], dtype=np.int32)
        cv2.fillPoly(img, [tail_pts], fin_color)

        # Dorsal fin (top)
        if self.fish_style != "bird":
            fin_pts = np.array([
                [int(x - sin_a * width * 0.3), int(y + cos_a * width * 0.3)],
                [int(x + cos_a * length * 0.1 - sin_a * width * 0.8),
                 int(y + sin_a * length * 0.1 + cos_a * width * 0.8)],
                [int(x + cos_a * length * 0.2 - sin_a * width * 0.3),
                 int(y + sin_a * length * 0.2 + cos_a * width * 0.3)]
            ], dtype=np.int32)
            cv2.fillPoly(img, [fin_pts], fin_color)

        # Eye
        eye_x = int(x + cos_a * length * 0.25 - sin_a * width * 0.15)
        eye_y = int(y + sin_a * length * 0.25 + cos_a * width * 0.15)
        cv2.circle(img, (eye_x, eye_y), max(2, int(size * 2)), (255, 255, 255), -1)
        cv2.circle(img, (eye_x, eye_y), max(1, int(size * 1)), (0, 0, 0), -1)

    def _draw_bird(self, img: np.ndarray, x: float, y: float, angle: float,
                   size: float, color: Tuple, speed: float):
        """Draw a bird silhouette."""
        length = self.base_length * size * 0.8
        wingspan = self.base_width * size * 2.5

        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        # Wing flap based on speed and position
        flap = math.sin(x * 0.2 + speed * 10) * 0.3

        # Body (small triangle)
        body_pts = np.array([
            [int(x + cos_a * length * 0.5), int(y + sin_a * length * 0.5)],
            [int(x - cos_a * length * 0.3 - sin_a * 3), int(y - sin_a * length * 0.3 + cos_a * 3)],
            [int(x - cos_a * length * 0.3 + sin_a * 3), int(y - sin_a * length * 0.3 - cos_a * 3)]
        ], dtype=np.int32)
        cv2.fillPoly(img, [body_pts], color)

        # Wings (curved lines)
        wing_angle = angle + math.pi / 2 + flap
        for side in [-1, 1]:
            wing_pts = []
            for i in range(5):
                t = i / 4
                wx = x + side * math.cos(wing_angle) * wingspan * t * (1 - t * 0.3)
                wy = y + side * math.sin(wing_angle) * wingspan * t * (1 - t * 0.3)
                # Add some curve
                wx += cos_a * length * 0.2 * (1 - t)
                wing_pts.append([int(wx), int(wy)])

            if len(wing_pts) >= 2:
                cv2.polylines(img, [np.array(wing_pts)], False, color, 2)

    def update_trails(self, boid_data: List[dict]):
        """Update trail history for all boids."""
        for i, boid in enumerate(boid_data):
            if i not in self.trails:
                self.trails[i] = deque(maxlen=self.max_trail_length)
            self.trails[i].append((boid['x'], boid['y']))

        # Clean up trails for removed boids
        current_indices = set(range(len(boid_data)))
        for key in list(self.trails.keys()):
            if key not in current_indices:
                del self.trails[key]

    def render(self, frame: np.ndarray, boid_data: List[dict],
               fear_points: List[Tuple] = None, attract_points: List[Tuple] = None) -> np.ndarray:
        """
        Render boids onto a frame.

        Args:
            frame: Background frame (camera image)
            boid_data: List of boid dictionaries from simulation
            fear_points: Optional list of fear points to visualize
            attract_points: Optional list of attract points to visualize

        Returns:
            Frame with boids rendered on top
        """
        if self.enable_trails:
            self.update_trails(boid_data)

        # Create overlay for semi-transparent rendering
        overlay = frame.copy()

        # Draw shadows first (behind everything)
        if self.enable_shadows:
            for i, boid in enumerate(boid_data):
                shadow_x = boid['x'] + 5
                shadow_y = boid['y'] + 5
                cv2.circle(overlay, (int(shadow_x), int(shadow_y)),
                          int(self.base_length * boid['size'] * 0.4),
                          (30, 30, 30), -1)

            # Blend shadows
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            overlay = frame.copy()

        # Draw trails
        if self.enable_trails:
            for i, boid in enumerate(boid_data):
                if i in self.trails and len(self.trails[i]) > 1:
                    points = list(self.trails[i])
                    body_color, _ = self._get_fish_color(boid['hue'], boid['speed'])

                    for j in range(1, len(points)):
                        alpha = j / len(points)
                        thickness = max(1, int(3 * alpha * boid['size']))
                        color = tuple(int(c * alpha * 0.5) for c in body_color)

                        pt1 = (int(points[j-1][0]), int(points[j-1][1]))
                        pt2 = (int(points[j][0]), int(points[j][1]))
                        cv2.line(overlay, pt1, pt2, color, thickness)

        # Draw fish/birds
        for boid in boid_data:
            body_color, fin_color = self._get_fish_color(boid['hue'], boid['speed'])

            if self.fish_style == "bird":
                self._draw_bird(overlay, boid['x'], boid['y'], boid['angle'],
                               boid['size'], body_color, boid['speed'])
            else:
                self._draw_fish(overlay, boid['x'], boid['y'], boid['angle'],
                               boid['size'], body_color, fin_color, boid['speed'])

        # Draw interaction points
        if fear_points:
            for fx, fy, strength in fear_points:
                radius = int(50 + strength * 30)
                cv2.circle(overlay, (int(fx), int(fy)), radius, (0, 0, 200), 2)
                cv2.circle(overlay, (int(fx), int(fy)), 5, (0, 0, 255), -1)

        if attract_points:
            for ax, ay, strength in attract_points:
                radius = int(40 + strength * 20)
                cv2.circle(overlay, (int(ax), int(ay)), radius, (0, 200, 0), 2)
                cv2.circle(overlay, (int(ax), int(ay)), 5, (0, 255, 0), -1)

        # Blend overlay with original
        result = cv2.addWeighted(overlay, 0.9, frame, 0.1, 0)

        return result

    def draw_ui(self, frame: np.ndarray, num_boids: int, fps: float,
                mode: str, instructions: bool = True):
        """Draw UI overlay."""
        h, w = frame.shape[:2]

        # Semi-transparent background for text
        cv2.rectangle(frame, (10, 10), (250, 90), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (250, 90), (100, 100, 100), 1)

        # Info text
        cv2.putText(frame, f"Boids: {num_boids}", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {fps:.1f}", (150, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Style: {self.fish_style}", (20, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"Mode: {mode}", (20, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if instructions:
            # Bottom instructions
            cv2.rectangle(frame, (10, h - 35), (w - 10, h - 10), (0, 0, 0), -1)
            cv2.putText(frame, "Q:Quit | 1-4:Style | +/-:Boids | Space:Mode | T:Trails | H:Help",
                       (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
