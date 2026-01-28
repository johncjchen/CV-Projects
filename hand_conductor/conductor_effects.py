"""
Visual and audio effects for conductor mode.

Creates visual feedback based on hand movements:
- Particle trails following fingertips
- Wave patterns based on hand velocity
- Color changes based on hand height
- Optional sound generation
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from collections import deque
import time
import math


@dataclass
class Particle:
    """A single particle for visual effects."""
    x: float
    y: float
    vx: float
    vy: float
    life: float  # 0-1, decreases over time
    color: Tuple[int, int, int]
    size: float


class ParticleSystem:
    """Particle system for visual effects."""

    def __init__(self, max_particles: int = 500):
        self.max_particles = max_particles
        self.particles: List[Particle] = []
        self.last_update = time.time()

    def emit(self, x: float, y: float, count: int = 5,
             velocity: Tuple[float, float] = (0, 0),
             color: Tuple[int, int, int] = (255, 200, 100),
             spread: float = 50.0, size: float = 5.0):
        """Emit particles from a point."""
        for _ in range(count):
            angle = np.random.uniform(0, 2 * np.pi)
            speed = np.random.uniform(0, spread)
            vx = velocity[0] * 0.5 + speed * np.cos(angle)
            vy = velocity[1] * 0.5 + speed * np.sin(angle)

            # Vary color slightly
            color_var = tuple(
                max(0, min(255, c + np.random.randint(-20, 20)))
                for c in color
            )

            particle = Particle(
                x=x + np.random.uniform(-5, 5),
                y=y + np.random.uniform(-5, 5),
                vx=vx,
                vy=vy,
                life=1.0,
                color=color_var,
                size=size * np.random.uniform(0.5, 1.5)
            )
            self.particles.append(particle)

        # Remove excess particles
        while len(self.particles) > self.max_particles:
            self.particles.pop(0)

    def update(self, dt: float = None):
        """Update all particles."""
        if dt is None:
            current_time = time.time()
            dt = current_time - self.last_update
            self.last_update = current_time

        # Update particles
        surviving = []
        for p in self.particles:
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vy += 50 * dt  # Gravity
            p.life -= dt * 0.5  # Fade out

            if p.life > 0:
                surviving.append(p)

        self.particles = surviving

    def get_particles(self) -> List[Particle]:
        """Get all active particles."""
        return self.particles


class Trail:
    """A trail following a point."""

    def __init__(self, max_length: int = 50, fade: bool = True):
        self.points: deque = deque(maxlen=max_length)
        self.fade = fade

    def add_point(self, x: float, y: float):
        """Add a point to the trail."""
        self.points.append((x, y, time.time()))

    def get_points(self) -> List[Tuple[float, float, float]]:
        """Get trail points with alpha values."""
        if not self.points:
            return []

        result = []
        total = len(self.points)
        for i, (x, y, t) in enumerate(self.points):
            alpha = (i + 1) / total if self.fade else 1.0
            result.append((x, y, alpha))
        return result

    def clear(self):
        """Clear the trail."""
        self.points.clear()


class ConductorEffects:
    """
    Visual effects system for conductor mode.

    Creates mesmerizing visual feedback based on hand movements.
    """

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height

        # Particle system
        self.particles = ParticleSystem(max_particles=1000)

        # Trails for each fingertip (by hand side and finger)
        self.trails: Dict[str, Trail] = {}

        # Wave effect parameters
        self.wave_amplitude = 0.0
        self.wave_frequency = 0.0
        self.wave_phase = 0.0

        # Color based on hand height
        self.current_hue = 0.0

        # Rhythm detection
        self.beat_history: deque = deque(maxlen=20)
        self.last_beat_time = 0.0
        self.tempo = 120.0  # BPM estimate

    def update(self, hands_data: List[dict]):
        """
        Update effects based on hand data.

        Args:
            hands_data: List of dicts with 'landmarks', 'motion', 'side' keys
        """
        self.particles.update()

        for hand in hands_data:
            side = hand['side'].name
            landmarks = hand['landmarks']
            motion = hand['motion']

            # Update trails for fingertips
            fingertip_indices = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
            fingertip_names = ['thumb', 'index', 'middle', 'ring', 'pinky']

            for idx, name in zip(fingertip_indices, fingertip_names):
                trail_key = f"{side}_{name}"
                if trail_key not in self.trails:
                    self.trails[trail_key] = Trail(max_length=30)

                lm = landmarks.landmarks[idx]
                x = int(lm[0] * self.width)
                y = int(lm[1] * self.height)
                self.trails[trail_key].add_point(x, y)

            # Emit particles based on speed
            speed = motion.speed
            if speed > 0.5:
                # Emit from palm
                palm = landmarks.palm_center
                px = int(palm[0] * self.width)
                py = int(palm[1] * self.height)

                # Color based on height (y position)
                hue = (1 - palm[1]) * 180  # 0 at bottom, 180 at top
                color = self._hsv_to_rgb(hue, 1.0, 1.0)

                # Particle count based on speed
                count = min(20, int(speed * 30))
                velocity = (motion.velocity[0] * 500, motion.velocity[1] * 500)

                self.particles.emit(px, py, count=count, velocity=velocity,
                                   color=color, spread=30 + speed * 50,
                                   size=3 + speed * 5)

            # Update wave parameters based on motion
            self.wave_amplitude = min(50, self.wave_amplitude * 0.95 + speed * 20)
            self.wave_frequency = max(0.01, abs(motion.angular_velocity) * 0.1)

            # Detect beats (sudden acceleration)
            accel_magnitude = np.linalg.norm(motion.acceleration)
            if accel_magnitude > 2.0 and time.time() - self.last_beat_time > 0.2:
                self.beat_history.append(time.time())
                self.last_beat_time = time.time()

                # Estimate tempo from beat history
                if len(self.beat_history) >= 2:
                    intervals = np.diff(list(self.beat_history))
                    avg_interval = np.mean(intervals)
                    if avg_interval > 0:
                        self.tempo = 60.0 / avg_interval

        # Update wave phase
        self.wave_phase += 0.1

    def get_render_data(self) -> dict:
        """
        Get all data needed for rendering effects.

        Returns:
            Dict with particles, trails, waves, etc.
        """
        # Compile trail data
        trail_data = {}
        for key, trail in self.trails.items():
            trail_data[key] = trail.get_points()

        return {
            'particles': self.particles.get_particles(),
            'trails': trail_data,
            'wave_amplitude': self.wave_amplitude,
            'wave_frequency': self.wave_frequency,
            'wave_phase': self.wave_phase,
            'tempo': self.tempo
        }

    def _hsv_to_rgb(self, h: float, s: float, v: float) -> Tuple[int, int, int]:
        """Convert HSV to RGB. H is 0-360, S and V are 0-1."""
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

        return (int((r + m) * 255), int((g + m) * 255), int((b + m) * 255))

    def clear(self):
        """Clear all effects."""
        self.particles.particles.clear()
        for trail in self.trails.values():
            trail.clear()
        self.wave_amplitude = 0
        self.beat_history.clear()


class DrawingCanvas:
    """Canvas for 3D drawing with hands."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.strokes: List[List[Tuple[int, int, Tuple[int, int, int]]]] = []
        self.current_stroke: Optional[List[Tuple[int, int, Tuple[int, int, int]]]] = None
        self.brush_color = (255, 255, 255)
        self.brush_size = 5

    def start_stroke(self):
        """Start a new stroke."""
        self.current_stroke = []

    def add_point(self, x: int, y: int, color: Tuple[int, int, int] = None):
        """Add point to current stroke."""
        if self.current_stroke is not None:
            c = color if color else self.brush_color
            self.current_stroke.append((x, y, c))

    def end_stroke(self):
        """End current stroke."""
        if self.current_stroke and len(self.current_stroke) > 1:
            self.strokes.append(self.current_stroke)
        self.current_stroke = None

    def get_strokes(self) -> List[List[Tuple[int, int, Tuple[int, int, int]]]]:
        """Get all strokes including current."""
        result = self.strokes.copy()
        if self.current_stroke:
            result.append(self.current_stroke)
        return result

    def clear(self):
        """Clear all strokes."""
        self.strokes.clear()
        self.current_stroke = None

    def undo(self):
        """Undo last stroke."""
        if self.strokes:
            self.strokes.pop()
