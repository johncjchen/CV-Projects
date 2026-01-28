#!/usr/bin/env python3
"""
AR Boids - Augmented Reality Fish/Boids Simulation

Overlays a flocking simulation on your camera feed where the boids
react to your hand movements - fleeing from open hands like scared fish
or gathering around closed fists like curious creatures.

Usage:
    python main.py [options]

Controls:
    Q/ESC: Quit
    1: Koi fish style
    2: Tropical fish style
    3: Simple style
    4: Bird style
    +/=: Add more boids
    -: Remove boids
    SPACE: Toggle interaction mode (fear/attract)
    T: Toggle trails
    S: Toggle shadows
    F: Toggle fullscreen
    R: Reset simulation
    H: Toggle help overlay
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import sys
import os
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boids import BoidsSimulation, BoidConfig
from renderer import FishRenderer
from shared.camera import Camera


class HandInteraction:
    """
    Handles hand detection and converts hand data to boid interaction points.
    """

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        # Landmark indices
        self.WRIST = 0
        self.THUMB_TIP = 4
        self.INDEX_TIP = 8
        self.MIDDLE_TIP = 12
        self.RING_TIP = 16
        self.PINKY_TIP = 20
        self.INDEX_MCP = 5
        self.PINKY_MCP = 17

    def process(self, frame: np.ndarray) -> dict:
        """
        Process frame and return hand interaction data.

        Returns dict with:
        - 'hands': list of hand data (palm position, is_open, fingertips)
        - 'fear_points': points boids should flee from
        - 'attract_points': points boids should gather around
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        h, w = frame.shape[:2]
        hands_data = []
        fear_points = []
        attract_points = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get palm center
                wrist = hand_landmarks.landmark[self.WRIST]
                index_mcp = hand_landmarks.landmark[self.INDEX_MCP]
                pinky_mcp = hand_landmarks.landmark[self.PINKY_MCP]

                palm_x = (wrist.x + index_mcp.x + pinky_mcp.x) / 3 * w
                palm_y = (wrist.y + index_mcp.y + pinky_mcp.y) / 3 * h

                # Check if hand is open (fingers extended)
                fingertips = [
                    hand_landmarks.landmark[self.THUMB_TIP],
                    hand_landmarks.landmark[self.INDEX_TIP],
                    hand_landmarks.landmark[self.MIDDLE_TIP],
                    hand_landmarks.landmark[self.RING_TIP],
                    hand_landmarks.landmark[self.PINKY_TIP]
                ]

                finger_pips = [
                    hand_landmarks.landmark[3],   # Thumb IP
                    hand_landmarks.landmark[6],   # Index PIP
                    hand_landmarks.landmark[10],  # Middle PIP
                    hand_landmarks.landmark[14],  # Ring PIP
                    hand_landmarks.landmark[18]   # Pinky PIP
                ]

                # Count extended fingers
                extended = 0
                for tip, pip in zip(fingertips[1:], finger_pips[1:]):  # Skip thumb
                    if tip.y < pip.y:  # Tip above pip = extended
                        extended += 1

                # Thumb check (different axis)
                if fingertips[0].x < finger_pips[0].x:  # Simplified thumb check
                    extended += 1

                is_open = extended >= 3

                # Calculate hand "intensity" based on how spread the fingers are
                spread = 0
                for tip in fingertips:
                    dist = np.sqrt((tip.x * w - palm_x) ** 2 + (tip.y * h - palm_y) ** 2)
                    spread += dist
                spread /= 5  # Average spread

                # Normalize intensity (0-3 range)
                intensity = min(3.0, spread / 50.0)

                hands_data.append({
                    'palm': (palm_x, palm_y),
                    'is_open': is_open,
                    'intensity': intensity,
                    'fingertips': [(t.x * w, t.y * h) for t in fingertips]
                })

                # Generate interaction points
                # Open hand = fear (fish swim away)
                # Closed hand = attract (fish gather curiously)
                if is_open:
                    fear_points.append((palm_x, palm_y, intensity))
                    # Also add fingertips as fear points
                    for tip in fingertips:
                        fear_points.append((tip.x * w, tip.y * h, intensity * 0.5))
                else:
                    attract_points.append((palm_x, palm_y, intensity))

        return {
            'hands': hands_data,
            'fear_points': fear_points,
            'attract_points': attract_points
        }

    def close(self):
        """Release resources."""
        self.hands.close()


class ARBoidsApp:
    """Main application for AR Boids simulation."""

    STYLES = ['koi', 'tropical', 'simple', 'bird']

    def __init__(self, args):
        self.args = args

        # Camera
        self.camera = Camera(args.camera, args.width, args.height)

        # Get actual frame size after camera init
        self.frame_width = args.width
        self.frame_height = args.height

        # Boids simulation
        self.config = BoidConfig(
            separation_weight=2.5,
            alignment_weight=1.0,
            cohesion_weight=1.0,
            max_speed=4.0,
            hand_fear_radius=180.0,
            hand_fear_force=4.0,
            hand_attract_radius=200.0,
            hand_attract_force=1.0
        )
        self.simulation = BoidsSimulation(
            self.frame_width, self.frame_height,
            num_boids=args.num_boids,
            config=self.config
        )

        # Renderer
        self.renderer = FishRenderer(
            enable_trails=True,
            enable_shadows=True,
            fish_style=args.style
        )

        # Hand interaction
        self.hand_interaction = HandInteraction()

        # State
        self.running = True
        self.fullscreen = args.fullscreen
        self.show_help = True
        self.interaction_mode = "auto"  # "auto", "fear", "attract"
        self.style_index = self.STYLES.index(args.style)

        # FPS tracking
        self.fps = 0
        self.frame_times = []

    def run(self):
        """Main application loop."""
        print("Starting AR Boids...")
        print(f"Boids: {self.args.num_boids}, Style: {self.args.style}")
        print("\nControls:")
        print("  Open hand: Fish swim away (fear)")
        print("  Closed fist: Fish gather around (attract)")
        print("  1-4: Change style | +/-: Add/remove boids")
        print("  Q: Quit | H: Toggle help")

        if not self.camera.start():
            print("Failed to start camera!")
            return 1

        # Create window
        cv2.namedWindow("AR Boids", cv2.WINDOW_NORMAL)
        if self.fullscreen:
            cv2.setWindowProperty("AR Boids", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow("AR Boids", self.frame_width, self.frame_height)

        try:
            while self.running:
                frame_start = time.time()

                ret, frame = self.camera.read()
                if not ret:
                    print("Failed to read from camera")
                    break

                # Mirror the frame
                frame = cv2.flip(frame, 1)

                # Update frame dimensions if needed
                h, w = frame.shape[:2]
                if w != self.frame_width or h != self.frame_height:
                    self.frame_width, self.frame_height = w, h
                    self.simulation.width = w
                    self.simulation.height = h

                # Process hands
                interaction = self.hand_interaction.process(frame)

                # Apply interaction to simulation based on mode
                if self.interaction_mode == "auto":
                    self.simulation.set_fear_points(interaction['fear_points'])
                    self.simulation.set_attract_points(interaction['attract_points'])
                elif self.interaction_mode == "fear":
                    # All hands cause fear
                    all_points = [(h['palm'][0], h['palm'][1], h['intensity'])
                                  for h in interaction['hands']]
                    self.simulation.set_fear_points(all_points)
                    self.simulation.set_attract_points([])
                else:  # attract
                    all_points = [(h['palm'][0], h['palm'][1], h['intensity'])
                                  for h in interaction['hands']]
                    self.simulation.set_fear_points([])
                    self.simulation.set_attract_points(all_points)

                # Update simulation
                self.simulation.update()

                # Render boids on frame
                boid_data = self.simulation.get_boid_data()
                frame = self.renderer.render(
                    frame, boid_data,
                    fear_points=interaction['fear_points'] if self.interaction_mode != "attract" else None,
                    attract_points=interaction['attract_points'] if self.interaction_mode != "fear" else None
                )

                # Draw hand landmarks for debugging
                self._draw_hands(frame, interaction['hands'])

                # Draw UI
                self.renderer.draw_ui(
                    frame,
                    num_boids=len(self.simulation.boids),
                    fps=self.fps,
                    mode=self.interaction_mode,
                    instructions=self.show_help
                )

                # Show frame
                cv2.imshow("AR Boids", frame)

                # Calculate FPS
                frame_time = time.time() - frame_start
                self.frame_times.append(frame_time)
                if len(self.frame_times) > 30:
                    self.frame_times.pop(0)
                self.fps = 1.0 / (sum(self.frame_times) / len(self.frame_times))

                # Handle input
                key = cv2.waitKey(1) & 0xFF
                self._handle_key(key)

        except KeyboardInterrupt:
            print("\nInterrupted")

        finally:
            self._cleanup()

        return 0

    def _draw_hands(self, frame, hands_data):
        """Draw hand indicators."""
        for hand in hands_data:
            px, py = hand['palm']
            is_open = hand['is_open']

            # Palm indicator
            color = (0, 0, 255) if is_open else (0, 255, 0)
            cv2.circle(frame, (int(px), int(py)), 10, color, -1)

            # Status text
            status = "OPEN (Fear)" if is_open else "CLOSED (Attract)"
            cv2.putText(frame, status, (int(px) - 50, int(py) - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Draw fingertips
            for fx, fy in hand['fingertips']:
                cv2.circle(frame, (int(fx), int(fy)), 5, (200, 200, 200), -1)

    def _handle_key(self, key):
        """Handle keyboard input."""
        if key in (ord('q'), ord('Q'), 27):
            self.running = False

        elif key == ord('1'):
            self._set_style('koi')
        elif key == ord('2'):
            self._set_style('tropical')
        elif key == ord('3'):
            self._set_style('simple')
        elif key == ord('4'):
            self._set_style('bird')

        elif key in (ord('+'), ord('=')):
            self.simulation.add_boids(10)
            print(f"Added boids. Total: {len(self.simulation.boids)}")

        elif key == ord('-'):
            self.simulation.remove_boids(10)
            print(f"Removed boids. Total: {len(self.simulation.boids)}")

        elif key == ord(' '):
            # Cycle interaction modes
            modes = ["auto", "fear", "attract"]
            idx = modes.index(self.interaction_mode)
            self.interaction_mode = modes[(idx + 1) % len(modes)]
            print(f"Interaction mode: {self.interaction_mode}")

        elif key in (ord('t'), ord('T')):
            self.renderer.enable_trails = not self.renderer.enable_trails
            print(f"Trails: {'ON' if self.renderer.enable_trails else 'OFF'}")

        elif key in (ord('s'), ord('S')):
            self.renderer.enable_shadows = not self.renderer.enable_shadows
            print(f"Shadows: {'ON' if self.renderer.enable_shadows else 'OFF'}")

        elif key in (ord('f'), ord('F')):
            self.fullscreen = not self.fullscreen
            if self.fullscreen:
                cv2.setWindowProperty("AR Boids", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty("AR Boids", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

        elif key in (ord('r'), ord('R')):
            # Reset simulation
            self.simulation = BoidsSimulation(
                self.frame_width, self.frame_height,
                num_boids=self.args.num_boids,
                config=self.config
            )
            self.renderer.trails.clear()
            print("Simulation reset")

        elif key in (ord('h'), ord('H')):
            self.show_help = not self.show_help

    def _set_style(self, style: str):
        """Change the visual style."""
        self.renderer.fish_style = style
        self.style_index = self.STYLES.index(style)
        self.renderer.trails.clear()
        print(f"Style: {style}")

    def _cleanup(self):
        """Clean up resources."""
        self.camera.stop()
        self.hand_interaction.close()
        cv2.destroyAllWindows()
        print("AR Boids closed.")


def main():
    parser = argparse.ArgumentParser(
        description="AR Boids - Fish that react to your hands",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Styles:
  koi      - Orange/red koi fish (default)
  tropical - Vibrant colorful fish
  simple   - Simple colored shapes
  bird     - Bird silhouettes

Examples:
  python main.py                     # Default settings
  python main.py --num-boids 200     # More fish
  python main.py --style tropical    # Tropical fish
  python main.py --fullscreen        # Fullscreen mode
        """
    )

    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index')
    parser.add_argument('--width', type=int, default=1280,
                        help='Camera/display width')
    parser.add_argument('--height', type=int, default=720,
                        help='Camera/display height')
    parser.add_argument('--num-boids', type=int, default=80,
                        help='Initial number of boids')
    parser.add_argument('--style', choices=['koi', 'tropical', 'simple', 'bird'],
                        default='koi', help='Visual style')
    parser.add_argument('--fullscreen', '-f', action='store_true',
                        help='Start in fullscreen mode')

    args = parser.parse_args()
    app = ARBoidsApp(args)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
