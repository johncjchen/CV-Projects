#!/usr/bin/env python3
"""
Hand Conductor - Hand and Finger Tracking for Spatial Control

Track your hands and fingers to manipulate space like an orchestra conductor.
Features multiple modes for different interactions.

Usage:
    python main.py [options]

Modes:
    1. Visualization (default) - See all hand landmarks and motion trails
    2. Conductor - Create visual effects with hand movements
    3. Drawing - Draw in 3D space with your fingertip
    4. Gestures - See detected gestures in real-time

Controls:
    Q/ESC: Quit
    1-4: Switch modes
    SPACE: Clear effects/drawing
    C: Toggle camera view
    F: Toggle fullscreen
    +/-: Adjust sensitivity
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import sys
import os
import time

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hand_tracker import HandTracker, HandLandmarks, HandMotion, Finger, HandSide
from conductor_effects import ConductorEffects, DrawingCanvas
from shared.camera import Camera, get_screen_resolution


class HandConductorApp:
    """Main application for hand tracking and conductor effects."""

    # Mode constants
    MODE_VISUALIZATION = 1
    MODE_CONDUCTOR = 2
    MODE_DRAWING = 3
    MODE_GESTURES = 4

    MODE_NAMES = {
        MODE_VISUALIZATION: "Visualization",
        MODE_CONDUCTOR: "Conductor",
        MODE_DRAWING: "Drawing",
        MODE_GESTURES: "Gestures"
    }

    def __init__(self, args):
        self.args = args

        # Screen resolution
        self.screen_width, self.screen_height = get_screen_resolution()
        if args.width:
            self.screen_width = args.width
        if args.height:
            self.screen_height = args.height

        # Components
        self.camera = Camera(args.camera, args.cam_width, args.cam_height)
        self.hand_tracker = HandTracker(history_length=15, smoothing=0.4)
        self.effects = ConductorEffects(self.screen_width, self.screen_height)
        self.canvas = DrawingCanvas(self.screen_width, self.screen_height)

        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # State
        self.mode = self.MODE_VISUALIZATION
        self.show_camera = True
        self.fullscreen = args.fullscreen
        self.running = True

        # Drawing state
        self.is_drawing = False
        self.draw_color_hue = 0

        # Colors
        self.COLORS = {
            'bg': (20, 20, 30),
            'text': (255, 255, 255),
            'accent': (100, 200, 255),
            'left_hand': (255, 150, 100),
            'right_hand': (100, 200, 255),
            'landmark': (0, 255, 0),
            'connection': (200, 200, 200)
        }

    def run(self):
        """Main application loop."""
        print("Starting Hand Conductor...")
        print(f"Screen: {self.screen_width}x{self.screen_height}")
        print("\nControls:")
        print("  1: Visualization mode")
        print("  2: Conductor mode")
        print("  3: Drawing mode")
        print("  4: Gestures mode")
        print("  SPACE: Clear")
        print("  C: Toggle camera")
        print("  Q/ESC: Quit")

        if not self.camera.start():
            print("Failed to start camera!")
            return 1

        # Create main window
        cv2.namedWindow("Hand Conductor", cv2.WINDOW_NORMAL)
        if self.fullscreen:
            cv2.setWindowProperty("Hand Conductor", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow("Hand Conductor", self.screen_width, self.screen_height)

        if self.show_camera:
            cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Camera", 320, 240)

        try:
            while self.running:
                ret, frame = self.camera.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)

                # Process hands
                hands_data = self._process_hands(frame)

                # Create display
                display = self._create_display(hands_data)

                # Show displays
                cv2.imshow("Hand Conductor", display)

                if self.show_camera:
                    camera_display = self._draw_camera_view(frame, hands_data)
                    cv2.imshow("Camera", camera_display)

                # Handle input
                key = cv2.waitKey(1) & 0xFF
                self._handle_key(key)

        except KeyboardInterrupt:
            print("\nInterrupted")

        finally:
            self._cleanup()

        return 0

    def _process_hands(self, frame):
        """Process frame and extract hand data."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        hands_data = []

        if results.multi_hand_landmarks and results.multi_handedness:
            h, w = frame.shape[:2]

            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                   results.multi_handedness):
                # Process landmarks
                landmarks = self.hand_tracker.process_landmarks(
                    hand_landmarks, handedness, w, h
                )

                # Calculate motion
                motion = self.hand_tracker.update_motion(landmarks)

                # Detect gestures
                gestures = {
                    'pinch': self.hand_tracker.detect_pinch(landmarks),
                    'fist': self.hand_tracker.detect_fist(landmarks),
                    'open_palm': self.hand_tracker.detect_open_palm(landmarks),
                    'pointing': self.hand_tracker.detect_pointing(landmarks),
                    'extended_count': self.hand_tracker.count_extended_fingers(landmarks)
                }

                hands_data.append({
                    'landmarks': landmarks,
                    'motion': motion,
                    'gestures': gestures,
                    'side': landmarks.side,
                    'mp_landmarks': hand_landmarks
                })

        return hands_data

    def _create_display(self, hands_data):
        """Create the main display based on current mode."""
        display = np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)
        display[:] = self.COLORS['bg']

        if self.mode == self.MODE_VISUALIZATION:
            self._draw_visualization(display, hands_data)
        elif self.mode == self.MODE_CONDUCTOR:
            self._draw_conductor(display, hands_data)
        elif self.mode == self.MODE_DRAWING:
            self._draw_drawing_mode(display, hands_data)
        elif self.mode == self.MODE_GESTURES:
            self._draw_gestures(display, hands_data)

        # Draw mode indicator
        self._draw_ui(display, hands_data)

        return display

    def _draw_visualization(self, display, hands_data):
        """Draw visualization mode - show landmarks and trails."""
        # Update effects for trails
        self.effects.update(hands_data)
        render_data = self.effects.get_render_data()

        # Draw trails
        for trail_key, points in render_data['trails'].items():
            if len(points) >= 2:
                # Determine color based on hand
                base_color = self.COLORS['left_hand'] if 'LEFT' in trail_key else self.COLORS['right_hand']

                for i in range(1, len(points)):
                    x1, y1, a1 = points[i - 1]
                    x2, y2, a2 = points[i]
                    alpha = (a1 + a2) / 2
                    color = tuple(int(c * alpha) for c in base_color)
                    thickness = max(1, int(3 * alpha))
                    cv2.line(display, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)

        # Draw hand landmarks
        for hand in hands_data:
            landmarks = hand['landmarks']
            color = self.COLORS['left_hand'] if hand['side'] == HandSide.LEFT else self.COLORS['right_hand']

            # Draw all landmarks
            for i, lm in enumerate(landmarks.landmarks):
                x = int(lm[0] * self.screen_width)
                y = int(lm[1] * self.screen_height)

                # Fingertips are larger
                if i in [4, 8, 12, 16, 20]:
                    cv2.circle(display, (x, y), 10, color, -1)
                    cv2.circle(display, (x, y), 12, (255, 255, 255), 2)
                else:
                    cv2.circle(display, (x, y), 5, color, -1)

            # Draw connections
            connections = self.mp_hands.HAND_CONNECTIONS
            for conn in connections:
                p1 = landmarks.landmarks[conn[0]]
                p2 = landmarks.landmarks[conn[1]]
                x1, y1 = int(p1[0] * self.screen_width), int(p1[1] * self.screen_height)
                x2, y2 = int(p2[0] * self.screen_width), int(p2[1] * self.screen_height)
                cv2.line(display, (x1, y1), (x2, y2), self.COLORS['connection'], 2)

            # Draw velocity vector
            motion = hand['motion']
            palm = landmarks.palm_center
            px = int(palm[0] * self.screen_width)
            py = int(palm[1] * self.screen_height)

            if motion.speed > 0.1:
                vx = int(motion.velocity[0] * 200)
                vy = int(motion.velocity[1] * 200)
                cv2.arrowedLine(display, (px, py), (px + vx, py + vy),
                               (0, 255, 255), 3, tipLength=0.3)

    def _draw_conductor(self, display, hands_data):
        """Draw conductor mode - particle effects and waves."""
        self.effects.update(hands_data)
        render_data = self.effects.get_render_data()

        # Draw wave at bottom
        if render_data['wave_amplitude'] > 1:
            points = []
            for x in range(0, self.screen_width, 5):
                y = self.screen_height - 100 + int(
                    render_data['wave_amplitude'] *
                    np.sin(x * render_data['wave_frequency'] + render_data['wave_phase'])
                )
                points.append((x, y))

            if len(points) >= 2:
                for i in range(1, len(points)):
                    hue = (i / len(points)) * 180
                    color = self._hsv_to_bgr(hue, 1.0, 1.0)
                    cv2.line(display, points[i - 1], points[i], color, 3)

        # Draw particles
        for particle in render_data['particles']:
            if particle.life > 0:
                alpha = particle.life
                color = tuple(int(c * alpha) for c in particle.color)
                size = max(1, int(particle.size * alpha))
                cv2.circle(display, (int(particle.x), int(particle.y)), size, color, -1)

        # Draw trails with glow effect
        for trail_key, points in render_data['trails'].items():
            if len(points) >= 2:
                # Determine color based on finger
                if 'index' in trail_key:
                    base_hue = 0  # Red
                elif 'middle' in trail_key:
                    base_hue = 60  # Yellow
                elif 'ring' in trail_key:
                    base_hue = 120  # Green
                elif 'pinky' in trail_key:
                    base_hue = 180  # Cyan
                else:  # thumb
                    base_hue = 270  # Purple

                for i in range(1, len(points)):
                    x1, y1, a1 = points[i - 1]
                    x2, y2, a2 = points[i]
                    alpha = (a1 + a2) / 2
                    hue = (base_hue + i * 3) % 360
                    color = self._hsv_to_bgr(hue, 1.0, alpha)
                    thickness = max(1, int(8 * alpha))
                    cv2.line(display, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)

        # Draw hand positions with glow
        for hand in hands_data:
            landmarks = hand['landmarks']
            color = self.COLORS['left_hand'] if hand['side'] == HandSide.LEFT else self.COLORS['right_hand']

            # Draw fingertips with glow
            for idx, name in [(4, 'thumb'), (8, 'index'), (12, 'middle'), (16, 'ring'), (20, 'pinky')]:
                lm = landmarks.landmarks[idx]
                x = int(lm[0] * self.screen_width)
                y = int(lm[1] * self.screen_height)

                # Glow effect
                for r in range(20, 5, -3):
                    alpha = (20 - r) / 15
                    glow_color = tuple(int(c * alpha) for c in color)
                    cv2.circle(display, (x, y), r, glow_color, -1)
                cv2.circle(display, (x, y), 5, (255, 255, 255), -1)

        # Tempo display
        cv2.putText(display, f"Tempo: {render_data['tempo']:.0f} BPM",
                   (self.screen_width - 200, 40), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, self.COLORS['text'], 2)

    def _draw_drawing_mode(self, display, hands_data):
        """Draw drawing mode - fingertip painting."""
        # Check for pinch gesture to draw
        for hand in hands_data:
            gestures = hand['gestures']
            landmarks = hand['landmarks']

            is_pinching, pinch_dist = gestures['pinch']

            if is_pinching:
                if not self.is_drawing:
                    self.canvas.start_stroke()
                    self.is_drawing = True

                # Get index fingertip position
                tip = landmarks.index_tip
                x = int(tip[0] * self.screen_width)
                y = int(tip[1] * self.screen_height)

                # Color based on y position (height)
                self.draw_color_hue = (self.draw_color_hue + 2) % 360
                color = self._hsv_to_bgr(self.draw_color_hue, 1.0, 1.0)

                self.canvas.add_point(x, y, color)
            else:
                if self.is_drawing:
                    self.canvas.end_stroke()
                    self.is_drawing = False

        # Draw all strokes
        for stroke in self.canvas.get_strokes():
            if len(stroke) >= 2:
                for i in range(1, len(stroke)):
                    x1, y1, c1 = stroke[i - 1]
                    x2, y2, c2 = stroke[i]
                    # Blend colors
                    color = tuple((c1[j] + c2[j]) // 2 for j in range(3))
                    cv2.line(display, (x1, y1), (x2, y2), color, 4)

        # Draw cursor for current drawing hand
        for hand in hands_data:
            tip = hand['landmarks'].index_tip
            x = int(tip[0] * self.screen_width)
            y = int(tip[1] * self.screen_height)

            gestures = hand['gestures']
            is_pinching, _ = gestures['pinch']

            if is_pinching:
                cv2.circle(display, (x, y), 15, (255, 255, 255), -1)
                cv2.circle(display, (x, y), 18, (0, 255, 0), 2)
            else:
                cv2.circle(display, (x, y), 10, (150, 150, 150), 2)

        # Instructions
        cv2.putText(display, "Pinch to draw | SPACE to clear",
                   (20, self.screen_height - 20), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (150, 150, 150), 1)

    def _draw_gestures(self, display, hands_data):
        """Draw gesture detection mode."""
        y_offset = 100

        for i, hand in enumerate(hands_data):
            gestures = hand['gestures']
            landmarks = hand['landmarks']
            side_name = "LEFT" if hand['side'] == HandSide.LEFT else "RIGHT"

            # Hand label
            color = self.COLORS['left_hand'] if hand['side'] == HandSide.LEFT else self.COLORS['right_hand']
            x_base = 50 if i == 0 else self.screen_width // 2 + 50

            cv2.putText(display, f"{side_name} HAND", (x_base, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            y_offset += 40

            # Finger states
            cv2.putText(display, "Fingers:", (x_base, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLORS['text'], 1)
            y_offset += 30

            finger_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
            for finger, name in zip(Finger, finger_names):
                extended = landmarks.fingers_extended[finger]
                state = "EXTENDED" if extended else "FOLDED"
                state_color = (0, 255, 0) if extended else (100, 100, 100)
                cv2.putText(display, f"  {name}: {state}", (x_base, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, state_color, 1)
                y_offset += 25

            y_offset += 20

            # Detected gestures
            cv2.putText(display, "Gestures:", (x_base, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLORS['text'], 1)
            y_offset += 30

            detected = []
            if gestures['open_palm']:
                detected.append("OPEN PALM")
            if gestures['fist']:
                detected.append("FIST")
            if gestures['pointing']:
                detected.append("POINTING")
            if gestures['pinch'][0]:
                detected.append(f"PINCH ({gestures['pinch'][1]:.3f})")

            if detected:
                for gesture in detected:
                    cv2.putText(display, f"  {gesture}", (x_base, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    y_offset += 30
            else:
                cv2.putText(display, "  (none)", (x_base, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
                y_offset += 30

            y_offset += 20

            # Motion info
            motion = hand['motion']
            cv2.putText(display, f"Speed: {motion.speed:.3f}", (x_base, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS['text'], 1)
            y_offset += 25

            cv2.putText(display, f"Fingers up: {gestures['extended_count']}", (x_base, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS['text'], 1)

            # Reset y for next hand
            if i == 0:
                y_offset = 100

        # Draw small hand visualization
        for hand in hands_data:
            landmarks = hand['landmarks']
            color = self.COLORS['left_hand'] if hand['side'] == HandSide.LEFT else self.COLORS['right_hand']

            # Scale and position in bottom area
            offset_x = 100 if hand['side'] == HandSide.LEFT else self.screen_width - 300
            offset_y = self.screen_height - 250
            scale = 200

            # Draw landmarks
            for lm in landmarks.landmarks:
                x = int(offset_x + lm[0] * scale)
                y = int(offset_y + lm[1] * scale)
                cv2.circle(display, (x, y), 4, color, -1)

            # Draw connections
            for conn in self.mp_hands.HAND_CONNECTIONS:
                p1 = landmarks.landmarks[conn[0]]
                p2 = landmarks.landmarks[conn[1]]
                x1 = int(offset_x + p1[0] * scale)
                y1 = int(offset_y + p1[1] * scale)
                x2 = int(offset_x + p2[0] * scale)
                y2 = int(offset_y + p2[1] * scale)
                cv2.line(display, (x1, y1), (x2, y2), self.COLORS['connection'], 1)

        if not hands_data:
            cv2.putText(display, "No hands detected", (self.screen_width // 2 - 100, self.screen_height // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 2)

    def _draw_ui(self, display, hands_data):
        """Draw common UI elements."""
        # Mode indicator
        mode_name = self.MODE_NAMES[self.mode]
        cv2.rectangle(display, (0, 0), (250, 50), (40, 40, 40), -1)
        cv2.putText(display, f"Mode: {mode_name}", (10, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLORS['accent'], 2)

        # FPS
        fps_text = f"FPS: {self.camera.get_fps():.0f}"
        cv2.putText(display, fps_text, (self.screen_width - 100, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLORS['text'], 1)

        # Hand count
        hand_text = f"Hands: {len(hands_data)}"
        cv2.putText(display, hand_text, (self.screen_width - 100, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS['text'], 1)

        # Controls hint
        cv2.putText(display, "1-4: Modes | C: Camera | Q: Quit",
                   (10, self.screen_height - 10), cv2.FONT_HERSHEY_SIMPLEX,
                   0.4, (100, 100, 100), 1)

    def _draw_camera_view(self, frame, hands_data):
        """Draw the camera window with hand landmarks."""
        for hand in hands_data:
            self.mp_drawing.draw_landmarks(
                frame,
                hand['mp_landmarks'],
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )

        return frame

    def _handle_key(self, key):
        """Handle keyboard input."""
        if key in (ord('q'), ord('Q'), 27):
            self.running = False

        elif key == ord('1'):
            self.mode = self.MODE_VISUALIZATION
            print("Mode: Visualization")

        elif key == ord('2'):
            self.mode = self.MODE_CONDUCTOR
            self.effects.clear()
            print("Mode: Conductor")

        elif key == ord('3'):
            self.mode = self.MODE_DRAWING
            print("Mode: Drawing")

        elif key == ord('4'):
            self.mode = self.MODE_GESTURES
            print("Mode: Gestures")

        elif key == ord(' '):
            # Clear based on mode
            if self.mode == self.MODE_CONDUCTOR:
                self.effects.clear()
            elif self.mode == self.MODE_DRAWING:
                self.canvas.clear()
            print("Cleared")

        elif key in (ord('c'), ord('C')):
            self.show_camera = not self.show_camera
            if self.show_camera:
                cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Camera", 320, 240)
            else:
                cv2.destroyWindow("Camera")
            print(f"Camera view: {'ON' if self.show_camera else 'OFF'}")

        elif key in (ord('f'), ord('F')):
            self.fullscreen = not self.fullscreen
            if self.fullscreen:
                cv2.setWindowProperty("Hand Conductor", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty("Hand Conductor", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            print(f"Fullscreen: {'ON' if self.fullscreen else 'OFF'}")

        elif key in (ord('z'), ord('Z')) and self.mode == self.MODE_DRAWING:
            self.canvas.undo()
            print("Undo")

    def _hsv_to_bgr(self, h: float, s: float, v: float):
        """Convert HSV to BGR for OpenCV."""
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

    def _cleanup(self):
        """Clean up resources."""
        self.camera.stop()
        self.hands.close()
        cv2.destroyAllWindows()
        print("\nHand Conductor closed.")


def main():
    parser = argparse.ArgumentParser(
        description="Hand Conductor - Track hands for spatial control",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  1 - Visualization: See landmarks and motion trails
  2 - Conductor: Create particle effects with movements
  3 - Drawing: Pinch to draw in space
  4 - Gestures: See detected gestures in real-time

Examples:
  python main.py                  # Start in visualization mode
  python main.py --fullscreen     # Fullscreen mode
  python main.py --camera 1       # Use camera 1
        """
    )

    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index')
    parser.add_argument('--cam-width', type=int, default=640,
                        help='Camera capture width')
    parser.add_argument('--cam-height', type=int, default=480,
                        help='Camera capture height')
    parser.add_argument('--width', type=int, default=None,
                        help='Display width (default: screen width)')
    parser.add_argument('--height', type=int, default=None,
                        help='Display height (default: screen height)')
    parser.add_argument('--fullscreen', '-f', action='store_true',
                        help='Start in fullscreen mode')

    args = parser.parse_args()
    app = HandConductorApp(args)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
