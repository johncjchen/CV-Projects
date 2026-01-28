#!/usr/bin/env python3
"""
Eye Attention Tracker

Tracks whether you're looking at the screen or away (e.g., at your phone).
Counts and displays the number of times you look away for more than 2 seconds.

Usage:
    python main.py [options]

Controls:
    Q or ESC: Quit
    R: Reset counter
    +/-: Adjust sensitivity
    M: Toggle minimal mode (overlay only)
    F: Toggle fullscreen camera view
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import sys
import os

# Add parent directory to path for shared modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaze_detector import GazeDetector, GazeDirection
from shared.camera import Camera
from shared.overlay import draw_text_with_background


class AttentionTracker:
    """Tracks attention state and manages look-away counting."""

    def __init__(self, look_away_threshold: float = 2.0):
        """
        Initialize the attention tracker.

        Args:
            look_away_threshold: Seconds of looking away before counting as distraction
        """
        self.look_away_threshold = look_away_threshold
        self.look_away_count = 0
        self.looking_away_since: float | None = None
        self.current_look_away_duration = 0.0
        self.total_attention_time = 0.0
        self.total_distraction_time = 0.0
        self.session_start = time.time()
        self.last_update = time.time()
        self._counted_this_look_away = False

    def update(self, looking_at_screen: bool) -> dict:
        """
        Update attention state.

        Args:
            looking_at_screen: Whether currently looking at screen

        Returns:
            Dict with current state information
        """
        current_time = time.time()
        delta = current_time - self.last_update
        self.last_update = current_time

        if looking_at_screen:
            self.total_attention_time += delta

            # Reset look-away tracking
            if self.looking_away_since is not None:
                self.looking_away_since = None
                self.current_look_away_duration = 0.0
                self._counted_this_look_away = False
        else:
            self.total_distraction_time += delta

            # Track look-away duration
            if self.looking_away_since is None:
                self.looking_away_since = current_time
                self._counted_this_look_away = False

            self.current_look_away_duration = current_time - self.looking_away_since

            # Count if exceeded threshold (only once per look-away)
            if self.current_look_away_duration >= self.look_away_threshold:
                if not self._counted_this_look_away:
                    self.look_away_count += 1
                    self._counted_this_look_away = True

        # Calculate attention percentage
        total_time = self.total_attention_time + self.total_distraction_time
        attention_percentage = (self.total_attention_time / total_time * 100) if total_time > 0 else 100.0

        return {
            "look_away_count": self.look_away_count,
            "looking_at_screen": looking_at_screen,
            "current_look_away_duration": self.current_look_away_duration,
            "threshold_progress": min(1.0, self.current_look_away_duration / self.look_away_threshold),
            "attention_percentage": attention_percentage,
            "session_duration": current_time - self.session_start
        }

    def reset(self):
        """Reset the counter and statistics."""
        self.look_away_count = 0
        self.looking_away_since = None
        self.current_look_away_duration = 0.0
        self.total_attention_time = 0.0
        self.total_distraction_time = 0.0
        self.session_start = time.time()
        self._counted_this_look_away = False


class AttentionTrackerApp:
    """Main application for eye attention tracking."""

    def __init__(self, args):
        self.args = args
        self.camera = Camera(args.camera, args.width, args.height)
        self.gaze_detector = GazeDetector(
            horizontal_threshold=args.horizontal_threshold,
            vertical_threshold=args.vertical_threshold
        )
        self.attention_tracker = AttentionTracker(args.look_away_time)

        # MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,  # Enables iris landmarks
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # UI state
        self.minimal_mode = args.minimal
        self.fullscreen = False
        self.show_landmarks = args.show_landmarks
        self.running = True

        # Colors
        self.COLOR_GOOD = (0, 200, 100)      # Green - looking at screen
        self.COLOR_WARNING = (0, 200, 255)   # Orange - starting to look away
        self.COLOR_BAD = (0, 0, 255)         # Red - looked away too long
        self.COLOR_TEXT = (255, 255, 255)
        self.COLOR_BG = (40, 40, 40)

    def run(self):
        """Main application loop."""
        print("Starting Eye Attention Tracker...")
        print(f"Look-away threshold: {self.args.look_away_time} seconds")
        print("\nControls:")
        print("  Q/ESC: Quit")
        print("  R: Reset counter")
        print("  M: Toggle minimal mode")
        print("  L: Toggle landmark display")
        print("  +/-: Adjust sensitivity")

        if not self.camera.start():
            print("Failed to start camera!")
            return 1

        # Create windows
        if not self.minimal_mode:
            cv2.namedWindow("Eye Attention Tracker", cv2.WINDOW_NORMAL)

        cv2.namedWindow("Attention Counter", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow("Attention Counter", 280, 140)
        cv2.moveWindow("Attention Counter", 20, 20)

        try:
            while self.running:
                ret, frame = self.camera.read()
                if not ret:
                    print("Failed to read from camera")
                    break

                # Flip horizontally for mirror effect
                frame = cv2.flip(frame, 1)

                # Process frame
                state, annotated_frame = self._process_frame(frame)

                # Draw UI
                if not self.minimal_mode:
                    self._draw_main_window(annotated_frame, state)

                self._draw_counter_overlay(state)

                # Handle input
                key = cv2.waitKey(1) & 0xFF
                self._handle_key(key)

        except KeyboardInterrupt:
            print("\nInterrupted by user")

        finally:
            self._cleanup()

        return 0

    def _process_frame(self, frame):
        """Process a frame and return attention state."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        looking_at_screen = False
        gaze_result = None
        annotated_frame = frame.copy()

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            h, w = frame.shape[:2]

            # Detect gaze
            gaze_result = self.gaze_detector.detect(face_landmarks, w, h)
            looking_at_screen = gaze_result.looking_at_screen

            # Draw landmarks if enabled
            if self.show_landmarks:
                self.mp_drawing.draw_landmarks(
                    annotated_frame,
                    face_landmarks,
                    self.mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                )

            # Draw eye regions
            self._draw_eye_indicators(annotated_frame, face_landmarks, w, h, gaze_result)

        # Update attention tracker
        state = self.attention_tracker.update(looking_at_screen)
        state["gaze_result"] = gaze_result
        state["face_detected"] = results.multi_face_landmarks is not None

        return state, annotated_frame

    def _draw_eye_indicators(self, frame, landmarks, w, h, gaze_result):
        """Draw indicators around eyes showing gaze direction."""
        # Get eye center points
        left_iris = landmarks.landmark[468]
        right_iris = landmarks.landmark[473]

        left_center = (int(left_iris.x * w), int(left_iris.y * h))
        right_center = (int(right_iris.x * w), int(right_iris.y * h))

        # Color based on attention
        color = self.COLOR_GOOD if gaze_result.looking_at_screen else self.COLOR_BAD

        # Draw iris circles
        cv2.circle(frame, left_center, 5, color, 2)
        cv2.circle(frame, right_center, 5, color, 2)

        # Draw gaze direction indicator
        if gaze_result.iris_position:
            horiz, vert = gaze_result.iris_position

            # Draw direction arrows from eye centers
            for center in [left_center, right_center]:
                end_x = int(center[0] + horiz * 20)
                end_y = int(center[1] + vert * 20)
                cv2.arrowedLine(frame, center, (end_x, end_y), color, 2, tipLength=0.3)

    def _draw_main_window(self, frame, state):
        """Draw the main camera window with overlays."""
        h, w = frame.shape[:2]

        # Status bar at top
        status_color = self.COLOR_GOOD if state["looking_at_screen"] else self.COLOR_BAD
        cv2.rectangle(frame, (0, 0), (w, 40), self.COLOR_BG, -1)

        status_text = "FOCUSED" if state["looking_at_screen"] else "DISTRACTED"
        cv2.putText(frame, status_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, status_color, 2)

        # Look-away count
        count_text = f"Look-aways: {state['look_away_count']}"
        cv2.putText(frame, count_text, (w - 180, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, self.COLOR_TEXT, 2)

        # Progress bar for current look-away
        if not state["looking_at_screen"]:
            bar_width = int(200 * state["threshold_progress"])
            bar_color = self.COLOR_WARNING if state["threshold_progress"] < 1.0 else self.COLOR_BAD

            cv2.rectangle(frame, (10, h - 30), (210, h - 10), self.COLOR_BG, -1)
            cv2.rectangle(frame, (10, h - 30), (10 + bar_width, h - 10), bar_color, -1)
            cv2.rectangle(frame, (10, h - 30), (210, h - 10), self.COLOR_TEXT, 1)

            time_text = f"{state['current_look_away_duration']:.1f}s / {self.attention_tracker.look_away_threshold:.1f}s"
            cv2.putText(frame, time_text, (220, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, self.COLOR_TEXT, 1)

        # FPS and info
        fps_text = f"FPS: {self.camera.get_fps():.1f}"
        cv2.putText(frame, fps_text, (w - 100, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, self.COLOR_TEXT, 1)

        # Face detection indicator
        if not state["face_detected"]:
            cv2.putText(frame, "No face detected", (w // 2 - 80, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.COLOR_BAD, 2)

        cv2.imshow("Eye Attention Tracker", frame)

    def _draw_counter_overlay(self, state):
        """Draw the small counter overlay window."""
        overlay = np.zeros((140, 280, 3), dtype=np.uint8)
        overlay[:] = self.COLOR_BG

        # Border color based on state
        border_color = self.COLOR_GOOD if state["looking_at_screen"] else self.COLOR_BAD
        cv2.rectangle(overlay, (0, 0), (279, 139), border_color, 3)

        # Counter (large)
        count_text = str(state["look_away_count"])
        cv2.putText(overlay, count_text, (20, 55), cv2.FONT_HERSHEY_SIMPLEX,
                    1.8, self.COLOR_TEXT, 3)

        # Label
        cv2.putText(overlay, "Look-aways", (20, 75), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (150, 150, 150), 1)

        # Status
        status = "FOCUSED" if state["looking_at_screen"] else "AWAY"
        status_color = self.COLOR_GOOD if state["looking_at_screen"] else self.COLOR_BAD
        cv2.putText(overlay, status, (150, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, status_color, 2)

        # Progress bar if looking away
        if not state["looking_at_screen"]:
            bar_width = int(120 * state["threshold_progress"])
            bar_color = self.COLOR_WARNING if state["threshold_progress"] < 1.0 else self.COLOR_BAD
            cv2.rectangle(overlay, (150, 55), (270, 70), (60, 60, 60), -1)
            cv2.rectangle(overlay, (150, 55), (150 + bar_width, 70), bar_color, -1)

        # Attention percentage
        pct_text = f"Focus: {state['attention_percentage']:.1f}%"
        cv2.putText(overlay, pct_text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, self.COLOR_TEXT, 1)

        # Session time
        mins = int(state["session_duration"]) // 60
        secs = int(state["session_duration"]) % 60
        time_text = f"Session: {mins:02d}:{secs:02d}"
        cv2.putText(overlay, time_text, (150, 100), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, self.COLOR_TEXT, 1)

        # Instructions
        cv2.putText(overlay, "Q:Quit R:Reset M:Minimal", (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)

        cv2.imshow("Attention Counter", overlay)

    def _handle_key(self, key):
        """Handle keyboard input."""
        if key in (ord('q'), ord('Q'), 27):  # Q or ESC
            self.running = False

        elif key in (ord('r'), ord('R')):
            self.attention_tracker.reset()
            print("Counter reset")

        elif key in (ord('m'), ord('M')):
            self.minimal_mode = not self.minimal_mode
            if self.minimal_mode:
                cv2.destroyWindow("Eye Attention Tracker")
            else:
                cv2.namedWindow("Eye Attention Tracker", cv2.WINDOW_NORMAL)
            print(f"Minimal mode: {'ON' if self.minimal_mode else 'OFF'}")

        elif key in (ord('l'), ord('L')):
            self.show_landmarks = not self.show_landmarks
            print(f"Landmarks: {'ON' if self.show_landmarks else 'OFF'}")

        elif key == ord('+') or key == ord('='):
            self.gaze_detector.vertical_threshold += 0.05
            self.gaze_detector.horizontal_threshold += 0.05
            print(f"Sensitivity decreased (thresholds: h={self.gaze_detector.horizontal_threshold:.2f}, v={self.gaze_detector.vertical_threshold:.2f})")

        elif key == ord('-'):
            self.gaze_detector.vertical_threshold = max(0.05, self.gaze_detector.vertical_threshold - 0.05)
            self.gaze_detector.horizontal_threshold = max(0.05, self.gaze_detector.horizontal_threshold - 0.05)
            print(f"Sensitivity increased (thresholds: h={self.gaze_detector.horizontal_threshold:.2f}, v={self.gaze_detector.vertical_threshold:.2f})")

    def _cleanup(self):
        """Clean up resources."""
        self.camera.stop()
        self.face_mesh.close()
        cv2.destroyAllWindows()
        print("\nSession Summary:")
        print(f"  Total look-aways: {self.attention_tracker.look_away_count}")
        print(f"  Focus percentage: {self.attention_tracker.total_attention_time / (self.attention_tracker.total_attention_time + self.attention_tracker.total_distraction_time + 1e-6) * 100:.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Eye Attention Tracker - Monitors if you're looking at the screen",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Run with defaults
  python main.py --minimal          # Run with only counter overlay
  python main.py --look-away-time 3 # Count after 3 seconds of looking away
  python main.py --camera 1         # Use camera index 1
        """
    )

    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index (default: 0)')
    parser.add_argument('--width', type=int, default=640,
                        help='Camera width (default: 640)')
    parser.add_argument('--height', type=int, default=480,
                        help='Camera height (default: 480)')
    parser.add_argument('--look-away-time', type=float, default=2.0,
                        help='Seconds of looking away before counting (default: 2.0)')
    parser.add_argument('--horizontal-threshold', type=float, default=0.25,
                        help='Horizontal gaze threshold (default: 0.25)')
    parser.add_argument('--vertical-threshold', type=float, default=0.20,
                        help='Vertical gaze threshold (default: 0.20)')
    parser.add_argument('--minimal', action='store_true',
                        help='Start in minimal mode (counter overlay only)')
    parser.add_argument('--show-landmarks', action='store_true',
                        help='Show face mesh landmarks')

    args = parser.parse_args()

    app = AttentionTrackerApp(args)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
