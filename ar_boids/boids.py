"""
Boids Simulation Engine

Implements Craig Reynolds' boids algorithm with:
- Separation: Avoid crowding neighbors
- Alignment: Steer towards average heading of neighbors
- Cohesion: Steer towards average position of neighbors

Plus additional behaviors for hand interaction.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
import random


@dataclass
class BoidConfig:
    """Configuration for boid behavior."""
    # Flocking weights
    separation_weight: float = 2.5
    alignment_weight: float = 1.0
    cohesion_weight: float = 1.0

    # Perception ranges
    separation_radius: float = 25.0
    perception_radius: float = 75.0

    # Movement limits
    max_speed: float = 4.0
    min_speed: float = 1.5
    max_force: float = 0.3

    # Boundary behavior
    boundary_margin: float = 50.0
    boundary_force: float = 0.5

    # Hand interaction
    hand_fear_radius: float = 150.0
    hand_fear_force: float = 3.0
    hand_attract_radius: float = 200.0
    hand_attract_force: float = 0.8


class Boid:
    """A single boid (bird-oid object)."""

    def __init__(self, x: float, y: float, config: BoidConfig):
        self.position = np.array([x, y], dtype=np.float64)
        self.velocity = np.array([
            random.uniform(-2, 2),
            random.uniform(-2, 2)
        ], dtype=np.float64)
        self.acceleration = np.zeros(2, dtype=np.float64)
        self.config = config

        # Visual properties
        self.hue = random.uniform(0, 60)  # Color variation
        self.size = random.uniform(0.8, 1.2)  # Size variation

    def apply_force(self, force: np.ndarray):
        """Apply a steering force."""
        self.acceleration += force

    def update(self):
        """Update position and velocity."""
        # Update velocity
        self.velocity += self.acceleration

        # Limit speed
        speed = np.linalg.norm(self.velocity)
        if speed > self.config.max_speed:
            self.velocity = self.velocity / speed * self.config.max_speed
        elif speed < self.config.min_speed and speed > 0:
            self.velocity = self.velocity / speed * self.config.min_speed

        # Update position
        self.position += self.velocity

        # Reset acceleration
        self.acceleration = np.zeros(2, dtype=np.float64)

    def get_angle(self) -> float:
        """Get heading angle in radians."""
        return np.arctan2(self.velocity[1], self.velocity[0])


class BoidsSimulation:
    """
    Manages a flock of boids with flocking behavior and external interactions.
    """

    def __init__(self, width: int, height: int, num_boids: int = 100,
                 config: Optional[BoidConfig] = None):
        self.width = width
        self.height = height
        self.config = config or BoidConfig()

        # Initialize boids
        self.boids: List[Boid] = []
        for _ in range(num_boids):
            x = random.uniform(50, width - 50)
            y = random.uniform(50, height - 50)
            self.boids.append(Boid(x, y, self.config))

        # External influences (hands)
        self.fear_points: List[Tuple[float, float, float]] = []  # (x, y, strength)
        self.attract_points: List[Tuple[float, float, float]] = []  # (x, y, strength)

        # Optimization: spatial grid for neighbor lookup
        self.grid_size = int(self.config.perception_radius)
        self.grid = {}

    def _build_spatial_grid(self):
        """Build spatial hash grid for efficient neighbor queries."""
        self.grid.clear()
        for i, boid in enumerate(self.boids):
            cell_x = int(boid.position[0] / self.grid_size)
            cell_y = int(boid.position[1] / self.grid_size)
            cell_key = (cell_x, cell_y)
            if cell_key not in self.grid:
                self.grid[cell_key] = []
            self.grid[cell_key].append(i)

    def _get_neighbors(self, boid: Boid, radius: float) -> List[int]:
        """Get indices of boids within radius using spatial grid."""
        neighbors = []
        cell_x = int(boid.position[0] / self.grid_size)
        cell_y = int(boid.position[1] / self.grid_size)
        cells_to_check = int(np.ceil(radius / self.grid_size)) + 1

        for dx in range(-cells_to_check, cells_to_check + 1):
            for dy in range(-cells_to_check, cells_to_check + 1):
                cell_key = (cell_x + dx, cell_y + dy)
                if cell_key in self.grid:
                    for idx in self.grid[cell_key]:
                        other = self.boids[idx]
                        if other is not boid:
                            dist = np.linalg.norm(boid.position - other.position)
                            if dist < radius:
                                neighbors.append(idx)
        return neighbors

    def _limit_force(self, force: np.ndarray) -> np.ndarray:
        """Limit force magnitude."""
        mag = np.linalg.norm(force)
        if mag > self.config.max_force:
            return force / mag * self.config.max_force
        return force

    def _separation(self, boid: Boid, neighbors: List[int]) -> np.ndarray:
        """Calculate separation steering force."""
        steering = np.zeros(2, dtype=np.float64)
        count = 0

        for idx in neighbors:
            other = self.boids[idx]
            diff = boid.position - other.position
            dist = np.linalg.norm(diff)

            if dist < self.config.separation_radius and dist > 0:
                # Weight by inverse distance
                steering += diff / (dist * dist)
                count += 1

        if count > 0:
            steering /= count
            if np.linalg.norm(steering) > 0:
                steering = steering / np.linalg.norm(steering) * self.config.max_speed
                steering -= boid.velocity
                steering = self._limit_force(steering)

        return steering * self.config.separation_weight

    def _alignment(self, boid: Boid, neighbors: List[int]) -> np.ndarray:
        """Calculate alignment steering force."""
        steering = np.zeros(2, dtype=np.float64)
        count = 0

        for idx in neighbors:
            steering += self.boids[idx].velocity
            count += 1

        if count > 0:
            steering /= count
            if np.linalg.norm(steering) > 0:
                steering = steering / np.linalg.norm(steering) * self.config.max_speed
                steering -= boid.velocity
                steering = self._limit_force(steering)

        return steering * self.config.alignment_weight

    def _cohesion(self, boid: Boid, neighbors: List[int]) -> np.ndarray:
        """Calculate cohesion steering force."""
        center = np.zeros(2, dtype=np.float64)
        count = 0

        for idx in neighbors:
            center += self.boids[idx].position
            count += 1

        if count > 0:
            center /= count
            desired = center - boid.position
            if np.linalg.norm(desired) > 0:
                desired = desired / np.linalg.norm(desired) * self.config.max_speed
                steering = desired - boid.velocity
                return self._limit_force(steering) * self.config.cohesion_weight

        return np.zeros(2, dtype=np.float64)

    def _boundary_force(self, boid: Boid) -> np.ndarray:
        """Keep boids within bounds with soft boundaries."""
        steering = np.zeros(2, dtype=np.float64)
        margin = self.config.boundary_margin
        force = self.config.boundary_force

        # Left boundary
        if boid.position[0] < margin:
            steering[0] = force * (margin - boid.position[0]) / margin
        # Right boundary
        elif boid.position[0] > self.width - margin:
            steering[0] = -force * (boid.position[0] - (self.width - margin)) / margin

        # Top boundary
        if boid.position[1] < margin:
            steering[1] = force * (margin - boid.position[1]) / margin
        # Bottom boundary
        elif boid.position[1] > self.height - margin:
            steering[1] = -force * (boid.position[1] - (self.height - margin)) / margin

        return steering

    def _fear_force(self, boid: Boid) -> np.ndarray:
        """Calculate force to flee from fear points (hands)."""
        steering = np.zeros(2, dtype=np.float64)

        for fx, fy, strength in self.fear_points:
            fear_pos = np.array([fx, fy])
            diff = boid.position - fear_pos
            dist = np.linalg.norm(diff)

            if dist < self.config.hand_fear_radius and dist > 0:
                # Inverse square falloff
                force_mag = strength * self.config.hand_fear_force * (1 - dist / self.config.hand_fear_radius) ** 2
                steering += diff / dist * force_mag

        return steering

    def _attract_force(self, boid: Boid) -> np.ndarray:
        """Calculate force towards attract points."""
        steering = np.zeros(2, dtype=np.float64)

        for ax, ay, strength in self.attract_points:
            attract_pos = np.array([ax, ay])
            diff = attract_pos - boid.position
            dist = np.linalg.norm(diff)

            if dist < self.config.hand_attract_radius and dist > 10:
                force_mag = strength * self.config.hand_attract_force * (1 - dist / self.config.hand_attract_radius)
                steering += diff / dist * force_mag

        return steering

    def set_fear_points(self, points: List[Tuple[float, float, float]]):
        """Set fear points (things boids flee from)."""
        self.fear_points = points

    def set_attract_points(self, points: List[Tuple[float, float, float]]):
        """Set attraction points (things boids are drawn to)."""
        self.attract_points = points

    def add_boids(self, count: int, near_point: Optional[Tuple[float, float]] = None):
        """Add more boids to the simulation."""
        for _ in range(count):
            if near_point:
                x = near_point[0] + random.uniform(-50, 50)
                y = near_point[1] + random.uniform(-50, 50)
            else:
                x = random.uniform(50, self.width - 50)
                y = random.uniform(50, self.height - 50)
            x = max(10, min(self.width - 10, x))
            y = max(10, min(self.height - 10, y))
            self.boids.append(Boid(x, y, self.config))

    def remove_boids(self, count: int):
        """Remove boids from simulation."""
        for _ in range(min(count, len(self.boids) - 10)):
            if self.boids:
                self.boids.pop()

    def update(self):
        """Update all boids."""
        # Build spatial grid for efficient neighbor lookup
        self._build_spatial_grid()

        # Calculate forces for each boid
        for boid in self.boids:
            neighbors = self._get_neighbors(boid, self.config.perception_radius)

            # Core flocking behaviors
            separation = self._separation(boid, neighbors)
            alignment = self._alignment(boid, neighbors)
            cohesion = self._cohesion(boid, neighbors)

            # Boundary avoidance
            boundary = self._boundary_force(boid)

            # External interactions
            fear = self._fear_force(boid)
            attract = self._attract_force(boid)

            # Apply all forces
            boid.apply_force(separation)
            boid.apply_force(alignment)
            boid.apply_force(cohesion)
            boid.apply_force(boundary)
            boid.apply_force(fear)
            boid.apply_force(attract)

        # Update positions
        for boid in self.boids:
            boid.update()

    def get_boid_data(self) -> List[dict]:
        """Get boid data for rendering."""
        return [
            {
                'x': boid.position[0],
                'y': boid.position[1],
                'angle': boid.get_angle(),
                'speed': np.linalg.norm(boid.velocity),
                'hue': boid.hue,
                'size': boid.size
            }
            for boid in self.boids
        ]
