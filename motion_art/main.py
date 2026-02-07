#!/usr/bin/env python3
"""
Motion Art - Create Art with Hand Movements

Paint with colorful particle trails using your hands. 
Multiple brush styles and effects for creative expression.

Usage:
    python main.py [options]

Brush Styles:
    1. Rainbow Trail - Color-cycling smooth trail
    2. Fire - Orange/red flame-like particles
    3. Sparkle - Twinkling star particles
    4. Neon - Glowing neon lines
    5. Watercolor - Soft, blending colors
    6. Galaxy - Stars and cosmic dust

Controls:
    1-6: Switch brush styles
    SPACE: Clear canvas
    S: Save artwork
    C: Toggle camera background
    +/-: Adjust brush size
    Q/ESC: Quit
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import sys
import os
import time
import random
from datetime import datetime
from collections import deque

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Particle:
    """A single particle in the effect system."""
    
    def __init__(self, x, y, color, size=5, lifetime=60, velocity=None):
        self.x = x
        self.y = y
        self.color = color
        self.size = size
        self.lifetime = lifetime
        self.max_lifetime = lifetime
        self.velocity = velocity or (random.uniform(-2, 2), random.uniform(-2, 2))
        self.alpha = 1.0
        
    def update(self):
        """Update particle state."""
        self.x += self.velocity[0]
        self.y += self.velocity[1]
        self.lifetime -= 1
        self.alpha = self.lifetime / self.max_lifetime
        self.size = max(1, int(self.size * 0.98))
        
    def is_alive(self):
        return self.lifetime > 0


class MotionArtApp:
    """Motion art application using hand tracking."""
    
    BRUSH_RAINBOW = 1
    BRUSH_FIRE = 2
    BRUSH_SPARKLE = 3
    BRUSH_NEON = 4
    BRUSH_WATERCOLOR = 5
    BRUSH_GALAXY = 6
    
    BRUSH_NAMES = {
        1: "Rainbow Trail",
        2: "Fire",
        3: "Sparkle",
        4: "Neon",
        5: "Watercolor",
        6: "Galaxy"
    }
    
    def __init__(self, camera_id=0, fullscreen=False):
        """Initialize the motion art app."""
        self.camera_id = camera_id
        self.fullscreen = fullscreen
        
        # MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # State
        self.current_brush = self.BRUSH_RAINBOW
        self.brush_size = 15
        self.running = True
        self.show_camera = True
        
        # Canvas and particles
        self.canvas = None
        self.particles = []
        self.trails = {0: deque(maxlen=50), 1: deque(maxlen=50)}  # Per-hand trails
        
        # Color cycling for rainbow
        self.hue = 0
        
        # Window
        self.window_name = "Motion Art"
        
    def hsv_to_bgr(self, h, s=255, v=255):
        """Convert HSV to BGR color."""
        hsv = np.uint8([[[h, s, v]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return tuple(map(int, bgr[0][0]))
        
    def get_fingertip_positions(self, hand_landmarks, frame_shape):
        """Get positions of all fingertips."""
        h, w = frame_shape[:2]
        tips = []
        
        # Fingertip landmark indices: thumb=4, index=8, middle=12, ring=16, pinky=20
        tip_indices = [4, 8, 12, 16, 20]
        
        for idx in tip_indices:
            lm = hand_landmarks.landmark[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            tips.append((x, y))
            
        return tips
        
    def get_index_finger(self, hand_landmarks, frame_shape):
        """Get index fingertip position."""
        h, w = frame_shape[:2]
        lm = hand_landmarks.landmark[8]  # Index tip
        return int(lm.x * w), int(lm.y * h)
        
    def spawn_rainbow_particles(self, x, y):
        """Spawn rainbow trail particles."""
        color = self.hsv_to_bgr(self.hue)
        self.hue = (self.hue + 3) % 180
        
        for _ in range(3):
            offset_x = random.randint(-5, 5)
            offset_y = random.randint(-5, 5)
            self.particles.append(Particle(
                x + offset_x, y + offset_y,
                color,
                size=self.brush_size,
                lifetime=40
            ))
            
    def spawn_fire_particles(self, x, y):
        """Spawn fire particles."""
        colors = [(0, 69, 255), (0, 140, 255), (0, 200, 255), (0, 255, 255)]
        
        for _ in range(5):
            color = random.choice(colors)
            offset_x = random.randint(-10, 10)
            velocity = (random.uniform(-1, 1), random.uniform(-5, -1))  # Rise up
            
            self.particles.append(Particle(
                x + offset_x, y,
                color,
                size=random.randint(self.brush_size - 5, self.brush_size + 5),
                lifetime=30,
                velocity=velocity
            ))
            
    def spawn_sparkle_particles(self, x, y):
        """Spawn sparkle particles."""
        colors = [(255, 255, 255), (200, 200, 255), (255, 200, 200), (200, 255, 200)]
        
        for _ in range(2):
            color = random.choice(colors)
            offset_x = random.randint(-20, 20)
            offset_y = random.randint(-20, 20)
            
            self.particles.append(Particle(
                x + offset_x, y + offset_y,
                color,
                size=random.randint(2, 6),
                lifetime=random.randint(10, 30),
                velocity=(0, 0)
            ))
            
    def spawn_neon_trail(self, hand_idx, x, y):
        """Add point to neon trail."""
        color = self.hsv_to_bgr(self.hue + hand_idx * 60)
        self.trails[hand_idx].append((x, y, color))
        self.hue = (self.hue + 2) % 180
        
    def spawn_watercolor_particles(self, x, y):
        """Spawn watercolor effect."""
        color = self.hsv_to_bgr(self.hue, s=150, v=200)
        self.hue = (self.hue + 1) % 180
        
        for _ in range(8):
            offset_x = random.randint(-15, 15)
            offset_y = random.randint(-15, 15)
            velocity = (random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5))
            
            self.particles.append(Particle(
                x + offset_x, y + offset_y,
                color,
                size=random.randint(self.brush_size, self.brush_size + 10),
                lifetime=50,
                velocity=velocity
            ))
            
    def spawn_galaxy_particles(self, x, y):
        """Spawn galaxy/cosmic particles."""
        # Stars
        for _ in range(3):
            color = (255, 255, 255)
            offset_x = random.randint(-30, 30)
            offset_y = random.randint(-30, 30)
            
            self.particles.append(Particle(
                x + offset_x, y + offset_y,
                color,
                size=random.randint(1, 4),
                lifetime=random.randint(20, 60),
                velocity=(random.uniform(-0.3, 0.3), random.uniform(-0.3, 0.3))
            ))
            
        # Cosmic dust
        dust_colors = [(255, 200, 150), (150, 200, 255), (200, 150, 255)]
        for _ in range(2):
            color = random.choice(dust_colors)
            offset_x = random.randint(-10, 10)
            offset_y = random.randint(-10, 10)
            
            self.particles.append(Particle(
                x + offset_x, y + offset_y,
                color,
                size=random.randint(5, 12),
                lifetime=40,
                velocity=(random.uniform(-1, 1), random.uniform(-1, 1))
            ))
            
    def spawn_particles(self, hand_idx, x, y):
        """Spawn particles based on current brush."""
        if self.current_brush == self.BRUSH_RAINBOW:
            self.spawn_rainbow_particles(x, y)
        elif self.current_brush == self.BRUSH_FIRE:
            self.spawn_fire_particles(x, y)
        elif self.current_brush == self.BRUSH_SPARKLE:
            self.spawn_sparkle_particles(x, y)
        elif self.current_brush == self.BRUSH_NEON:
            self.spawn_neon_trail(hand_idx, x, y)
        elif self.current_brush == self.BRUSH_WATERCOLOR:
            self.spawn_watercolor_particles(x, y)
        elif self.current_brush == self.BRUSH_GALAXY:
            self.spawn_galaxy_particles(x, y)
            
    def update_particles(self):
        """Update all particles."""
        for particle in self.particles:
            particle.update()
        self.particles = [p for p in self.particles if p.is_alive()]
        
    def draw_particles(self, frame):
        """Draw all particles on frame."""
        overlay = frame.copy()
        
        for particle in self.particles:
            alpha = particle.alpha
            color = particle.color
            
            # Draw with alpha blending
            if particle.size > 0:
                cv2.circle(overlay, (int(particle.x), int(particle.y)), 
                          particle.size, color, -1)
                          
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
    def draw_neon_trails(self, frame):
        """Draw neon line trails."""
        overlay = frame.copy()
        
        for hand_idx, trail in self.trails.items():
            if len(trail) < 2:
                continue
                
            points = list(trail)
            for i in range(1, len(points)):
                x1, y1, c1 = points[i-1]
                x2, y2, c2 = points[i]
                
                # Thickness based on position in trail (newer = thicker)
                thickness = int(2 + (i / len(points)) * self.brush_size)
                
                # Glow effect
                cv2.line(overlay, (x1, y1), (x2, y2), c2, thickness + 6)
                cv2.line(frame, (x1, y1), (x2, y2), c2, thickness)
                
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        
    def draw_on_canvas(self, hand_idx, x, y):
        """Draw on persistent canvas."""
        if self.canvas is None:
            return
            
        color = self.hsv_to_bgr(self.hue)
        cv2.circle(self.canvas, (x, y), self.brush_size, color, -1)
        
    def clear_canvas(self, frame_shape):
        """Clear the canvas."""
        self.canvas = np.zeros(frame_shape, dtype=np.uint8)
        self.particles.clear()
        for trail in self.trails.values():
            trail.clear()
        print("Canvas cleared!")
        
    def draw_ui(self, frame):
        """Draw UI overlay."""
        h, w = frame.shape[:2]
        
        # Brush name
        brush_name = self.BRUSH_NAMES.get(self.current_brush, "Unknown")
        text = f"Brush: {brush_name} | Size: {self.brush_size}"
        
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Particle count
        pcount = f"Particles: {len(self.particles)}"
        cv2.putText(frame, pcount, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(frame, pcount, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Controls
        hint = "1-6: Brush | SPACE: Clear | +/-: Size | S: Save | C: Camera | Q: Quit"
        cv2.putText(frame, hint, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
        cv2.putText(frame, hint, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        
    def save_artwork(self, frame):
        """Save current frame as artwork."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"motion_art_{timestamp}.png"
        cv2.imwrite(filename, frame)
        print(f"Saved: {filename}")
        
    def handle_key(self, key, frame_shape):
        """Handle keyboard input."""
        if key == ord('q') or key == 27:
            self.running = False
        elif key == ord(' '):
            self.clear_canvas(frame_shape)
        elif key == ord('c'):
            self.show_camera = not self.show_camera
        elif key == ord('s'):
            return 'save'
        elif key == ord('+') or key == ord('='):
            self.brush_size = min(50, self.brush_size + 2)
        elif key == ord('-') or key == ord('_'):
            self.brush_size = max(3, self.brush_size - 2)
        elif ord('1') <= key <= ord('6'):
            self.current_brush = key - ord('0')
            # Clear trails when switching brushes
            for trail in self.trails.values():
                trail.clear()
                
        return None
        
    def run(self):
        """Main application loop."""
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
            
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        if self.fullscreen:
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            
        print("Motion Art started!")
        print("Move your hands to paint. Press 1-6 for different brushes.")
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Initialize canvas if needed
            if self.canvas is None:
                self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process hands
            results = self.hands.process(rgb_frame)
            
            # Track hands and spawn particles
            if results.multi_hand_landmarks:
                for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Get index fingertip
                    x, y = self.get_index_finger(hand_landmarks, frame.shape)
                    
                    # Spawn particles
                    self.spawn_particles(hand_idx % 2, x, y)
            else:
                # Clear trails when hands are not detected
                if self.current_brush == self.BRUSH_NEON:
                    for trail in self.trails.values():
                        if len(trail) > 0:
                            trail.popleft()  # Fade out
                            
            # Update particles
            self.update_particles()
            
            # Prepare display
            if self.show_camera:
                display = frame.copy()
                # Darken camera for better effect visibility
                display = cv2.addWeighted(display, 0.4, np.zeros_like(display), 0.6, 0)
            else:
                display = np.zeros_like(frame)
                
            # Draw effects
            if self.current_brush == self.BRUSH_NEON:
                self.draw_neon_trails(display)
            self.draw_particles(display)
            
            # Draw UI
            self.draw_ui(display)
            
            # Show frame
            cv2.imshow(self.window_name, display)
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            action = self.handle_key(key, frame.shape)
            if action == 'save':
                self.save_artwork(display)
                
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Motion Art - Paint with hand movements")
    parser.add_argument("--camera", "-c", type=int, default=0,
                       help="Camera device ID (default: 0)")
    parser.add_argument("--fullscreen", "-f", action="store_true",
                       help="Start in fullscreen mode")
    parser.add_argument("--brush", "-b", type=int, default=1, choices=range(1, 7),
                       help="Starting brush (1-6, default: 1)")
    parser.add_argument("--size", "-s", type=int, default=15,
                       help="Initial brush size (default: 15)")
    parser.add_argument("--no-camera", action="store_true",
                       help="Start with camera background hidden")
    
    args = parser.parse_args()
    
    app = MotionArtApp(
        camera_id=args.camera,
        fullscreen=args.fullscreen
    )
    app.current_brush = args.brush
    app.brush_size = args.size
    app.show_camera = not args.no_camera
    
    try:
        app.run()
    except KeyboardInterrupt:
        print("\nGoodbye!")


if __name__ == "__main__":
    main()
