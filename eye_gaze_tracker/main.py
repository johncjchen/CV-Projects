#!/usr/bin/env python3
"""
Eye Gaze Screen Position Tracker

Tracks where on the screen you're looking using calibrated eye tracking.
Requires calibration before use.

Usage:
    python main.py                 # Run with existing calibration or start calibration
    python main.py --calibrate     # Force new calibration
    python main.py --calibration-file custom.json  # Use custom calibration file

Controls:
    Q or ESC: Quit
    C: Start calibration
    R: Reset gaze position smoothing
    +/-: Adjust smoothing
    SPACE: During calibration, confirm point
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import sys
import os
from datetime import datetime

# Add parent directory to path for shared modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calibration import GazeCalibrator, CalibrationPoint, CalibrationData, generate_calibration_grid
from eye_features import EyeFeatureExtractor
from shared.camera import Camera, get_screen_resolution


class CalibrationUI:
    """UI for the calibration process."""

    def __init__(self, screen_width: int, screen_height: int, grid_rows: int = 3, grid_cols: int = 3):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.grid_points = generate_calibration_grid(grid_rows, grid_cols)
        self.current_point_idx = 0
        self.collecting = False
        self.samples_per_point = 30
        self.current_sample_count = 0

        # Visual settings
        self.target_radius = 30
        self.target_color_idle = (100, 100, 100)
        self.target_color_active = (0, 255, 0)
        self.target_color_collecting = (0, 200, 255)
        self.bg_color = (30, 30, 30)

    def get_current_target(self):
        """Get current calibration target screen position."""
        if self.current_point_idx >= len(self.grid_points):
            return None
        point = self.grid_points[self.current_point_idx]
        x = int(point[0] * self.screen_width)
        y = int(point[1] * self.screen_height)
        return x, y

    def get_current_target_normalized(self):
        """Get current calibration target as normalized (0-1) coordinates."""
        if self.current_point_idx >= len(self.grid_points):
            return None
        return self.grid_points[self.current_point_idx]

    def start_collecting(self):
        """Start collecting samples for current point."""
        self.collecting = True
        self.current_sample_count = 0

    def add_sample(self):
        """Record a sample."""
        self.current_sample_count += 1
        if self.current_sample_count >= self.samples_per_point:
            self.collecting = False
            return True  # Done collecting for this point
        return False

    def next_point(self):
        """Move to next calibration point."""
        self.current_point_idx += 1
        self.collecting = False
        self.current_sample_count = 0
        return self.current_point_idx < len(self.grid_points)

    def is_complete(self):
        """Check if calibration is complete."""
        return self.current_point_idx >= len(self.grid_points)

    def reset(self):
        """Reset calibration UI."""
        self.current_point_idx = 0
        self.collecting = False
        self.current_sample_count = 0

    def draw(self, frame):
        """Draw calibration UI on frame."""
        frame[:] = self.bg_color

        # Draw all points
        for i, point in enumerate(self.grid_points):
            x = int(point[0] * self.screen_width)
            y = int(point[1] * self.screen_height)

            if i < self.current_point_idx:
                # Completed point
                color = (0, 200, 0)
                cv2.circle(frame, (x, y), 15, color, -1)
                cv2.circle(frame, (x, y), 20, color, 2)
            elif i == self.current_point_idx:
                # Current point
                if self.collecting:
                    color = self.target_color_collecting
                    # Pulsing effect
                    pulse = int(10 * np.sin(time.time() * 10))
                    radius = self.target_radius + pulse
                else:
                    color = self.target_color_active
                    radius = self.target_radius

                cv2.circle(frame, (x, y), radius, color, -1)
                cv2.circle(frame, (x, y), radius + 5, color, 2)

                # Progress ring if collecting
                if self.collecting:
                    progress = self.current_sample_count / self.samples_per_point
                    end_angle = int(360 * progress)
                    cv2.ellipse(frame, (x, y), (radius + 15, radius + 15),
                               -90, 0, end_angle, (0, 255, 0), 4)
            else:
                # Future point
                cv2.circle(frame, (x, y), 10, self.target_color_idle, -1)

        # Instructions
        if self.is_complete():
            text = "Calibration complete! Press any key to continue."
        elif self.collecting:
            text = f"Hold your gaze... ({self.current_sample_count}/{self.samples_per_point})"
        else:
            text = f"Look at the green target and press SPACE ({self.current_point_idx + 1}/{len(self.grid_points)})"

        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        text_x = (self.screen_width - text_size[0]) // 2
        cv2.putText(frame, text, (text_x, self.screen_height - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


class GazeVisualization:
    """Visualization for gaze tracking results."""

    def __init__(self, screen_width: int, screen_height: int):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.gaze_history = []
        self.max_history = 50
        self.smoothed_gaze = None
        self.smoothing = 0.3

    def update(self, gaze_x: float, gaze_y: float):
        """Update gaze position."""
        screen_x = int(gaze_x * self.screen_width)
        screen_y = int(gaze_y * self.screen_height)

        if self.smoothed_gaze is None:
            self.smoothed_gaze = (screen_x, screen_y)
        else:
            self.smoothed_gaze = (
                int(self.smoothing * self.smoothed_gaze[0] + (1 - self.smoothing) * screen_x),
                int(self.smoothing * self.smoothed_gaze[1] + (1 - self.smoothing) * screen_y)
            )

        self.gaze_history.append(self.smoothed_gaze)
        if len(self.gaze_history) > self.max_history:
            self.gaze_history.pop(0)

    def draw(self, frame):
        """Draw gaze visualization."""
        # Semi-transparent overlay
        overlay = frame.copy()

        # Draw gaze trail
        for i, pos in enumerate(self.gaze_history):
            alpha = i / len(self.gaze_history)
            radius = int(3 + 7 * alpha)
            color = (int(50 + 200 * alpha), int(200 * alpha), int(255 * (1 - alpha)))
            cv2.circle(overlay, pos, radius, color, -1)

        # Draw current gaze position
        if self.smoothed_gaze:
            x, y = self.smoothed_gaze
            # Outer glow
            cv2.circle(overlay, (x, y), 30, (0, 100, 255), 2)
            cv2.circle(overlay, (x, y), 20, (0, 150, 255), 2)
            # Inner dot
            cv2.circle(overlay, (x, y), 10, (0, 200, 255), -1)

            # Crosshair
            cv2.line(overlay, (x - 40, y), (x - 15, y), (0, 200, 255), 2)
            cv2.line(overlay, (x + 15, y), (x + 40, y), (0, 200, 255), 2)
            cv2.line(overlay, (x, y - 40), (x, y - 15), (0, 200, 255), 2)
            cv2.line(overlay, (x, y + 15), (x, y + 40), (0, 200, 255), 2)

            # Coordinates
            coord_text = f"({x}, {y})"
            cv2.putText(overlay, coord_text, (x + 45, y + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    def reset(self):
        """Reset gaze history."""
        self.gaze_history = []
        self.smoothed_gaze = None


class EyeGazeTrackerApp:
    """Main application for eye gaze tracking."""

    def __init__(self, args):
        self.args = args

        # Screen resolution
        if args.screen_width and args.screen_height:
            self.screen_width = args.screen_width
            self.screen_height = args.screen_height
        else:
            self.screen_width, self.screen_height = get_screen_resolution()

        print(f"Screen resolution: {self.screen_width}x{self.screen_height}")

        # Components
        self.camera = Camera(args.camera, args.cam_width, args.cam_height)
        self.feature_extractor = EyeFeatureExtractor(smoothing_factor=0.3)
        self.calibrator = GazeCalibrator(polynomial_degree=2)
        self.calibration_ui = CalibrationUI(self.screen_width, self.screen_height,
                                            args.grid_rows, args.grid_cols)
        self.gaze_viz = GazeVisualization(self.screen_width, self.screen_height)

        # MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # State
        self.mode = "tracking"  # "calibrating" or "tracking"
        self.calibration_points = []
        self.running = True

        # Paths
        self.calibration_file = args.calibration_file
        if not os.path.isabs(self.calibration_file):
            self.calibration_file = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                self.calibration_file
            )

    def run(self):
        """Main application loop."""
        print("Starting Eye Gaze Tracker...")
        print("\nControls:")
        print("  Q/ESC: Quit")
        print("  C: Start calibration")
        print("  R: Reset smoothing")
        print("  SPACE: Confirm calibration point")

        if not self.camera.start():
            print("Failed to start camera!")
            return 1

        # Try to load existing calibration
        if not self.args.calibrate:
            if self.calibrator.load(self.calibration_file):
                print("Loaded existing calibration")
            else:
                print("No calibration found. Starting calibration...")
                self.mode = "calibrating"
        else:
            self.mode = "calibrating"

        # Create windows
        cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Camera", 480, 360)

        cv2.namedWindow("Gaze Tracker", cv2.WINDOW_NORMAL)
        if self.args.fullscreen:
            cv2.setWindowProperty("Gaze Tracker", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow("Gaze Tracker", self.screen_width // 2, self.screen_height // 2)

        try:
            while self.running:
                ret, frame = self.camera.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                features, face_detected = self._process_frame(frame)

                if self.mode == "calibrating":
                    self._run_calibration(features, face_detected)
                else:
                    self._run_tracking(features, face_detected)

                # Show camera feed
                self._draw_camera_window(frame, features, face_detected)

                key = cv2.waitKey(1) & 0xFF
                self._handle_key(key)

        except KeyboardInterrupt:
            print("\nInterrupted")

        finally:
            self._cleanup()

        return 0

    def _process_frame(self, frame):
        """Process frame and extract eye features."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        features = None
        face_detected = False

        if results.multi_face_landmarks:
            face_detected = True
            h, w = frame.shape[:2]
            features = self.feature_extractor.extract(results.multi_face_landmarks[0], w, h)

        return features, face_detected

    def _run_calibration(self, features, face_detected):
        """Run calibration mode."""
        # Create calibration display
        display = np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)
        self.calibration_ui.draw(display)

        if self.calibration_ui.is_complete():
            # Finish calibration
            if self.calibrator.calibrate(self.calibration_points):
                # Save calibration
                cal_data = CalibrationData(
                    points=self.calibration_points,
                    screen_width=self.screen_width,
                    screen_height=self.screen_height,
                    timestamp=datetime.now().isoformat()
                )
                self.calibrator.save(self.calibration_file, cal_data)
                print("Calibration saved!")
                self.mode = "tracking"
            else:
                print("Calibration failed. Restarting...")
                self._restart_calibration()
        elif self.calibration_ui.collecting and features is not None:
            # Collect samples
            self.calibrator.add_sample(features)
            done = self.calibration_ui.add_sample()

            if done:
                # Finish this point
                avg_features = self.calibrator.finish_point_collection()
                if avg_features:
                    target = self.calibration_ui.get_current_target_normalized()
                    point = CalibrationPoint(
                        screen_x=target[0],
                        screen_y=target[1],
                        eye_features=avg_features
                    )
                    self.calibration_points.append(point)
                    self.calibration_ui.next_point()
                else:
                    print("Failed to collect samples, retrying...")
                    self.calibrator.start_point_collection()
                    self.calibration_ui.start_collecting()

        cv2.imshow("Gaze Tracker", display)

    def _run_tracking(self, features, face_detected):
        """Run tracking mode."""
        display = np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)
        display[:] = (40, 40, 40)

        # Draw grid for reference
        for i in range(1, 4):
            x = i * self.screen_width // 4
            cv2.line(display, (x, 0), (x, self.screen_height), (60, 60, 60), 1)
        for i in range(1, 4):
            y = i * self.screen_height // 4
            cv2.line(display, (0, y), (self.screen_width, y), (60, 60, 60), 1)

        if features is not None and self.calibrator.is_calibrated:
            gaze = self.calibrator.predict(features)
            if gaze:
                self.gaze_viz.update(gaze[0], gaze[1])
                self.gaze_viz.draw(display)

        # Status
        status = "Tracking" if face_detected else "No face detected"
        status_color = (0, 200, 0) if face_detected else (0, 0, 200)
        cv2.putText(display, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, status_color, 2)

        # Instructions
        cv2.putText(display, "C: Recalibrate | Q: Quit", (20, self.screen_height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.imshow("Gaze Tracker", display)

    def _draw_camera_window(self, frame, features, face_detected):
        """Draw the camera feed window."""
        h, w = frame.shape[:2]

        # Face detection status
        color = (0, 200, 0) if face_detected else (0, 0, 200)
        cv2.rectangle(frame, (0, 0), (w, 30), (40, 40, 40), -1)
        status = "Face OK" if face_detected else "No Face"
        cv2.putText(frame, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # FPS
        fps_text = f"FPS: {self.camera.get_fps():.1f}"
        cv2.putText(frame, fps_text, (w - 80, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Mode indicator
        mode_text = f"Mode: {self.mode.upper()}"
        cv2.putText(frame, mode_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Camera", frame)

    def _restart_calibration(self):
        """Restart the calibration process."""
        self.calibration_points = []
        self.calibration_ui.reset()
        self.calibrator = GazeCalibrator(polynomial_degree=2)

    def _handle_key(self, key):
        """Handle keyboard input."""
        if key in (ord('q'), ord('Q'), 27):
            self.running = False

        elif key in (ord('c'), ord('C')):
            print("Starting calibration...")
            self._restart_calibration()
            self.mode = "calibrating"

        elif key in (ord('r'), ord('R')):
            self.gaze_viz.reset()
            print("Gaze smoothing reset")

        elif key == ord(' ') and self.mode == "calibrating":
            if not self.calibration_ui.collecting and not self.calibration_ui.is_complete():
                self.calibrator.start_point_collection()
                self.calibration_ui.start_collecting()

        elif key == ord('+') or key == ord('='):
            self.gaze_viz.smoothing = min(0.9, self.gaze_viz.smoothing + 0.1)
            print(f"Smoothing: {self.gaze_viz.smoothing:.1f}")

        elif key == ord('-'):
            self.gaze_viz.smoothing = max(0.0, self.gaze_viz.smoothing - 0.1)
            print(f"Smoothing: {self.gaze_viz.smoothing:.1f}")

    def _cleanup(self):
        """Clean up resources."""
        self.camera.stop()
        self.face_mesh.close()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Eye Gaze Screen Position Tracker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Run with existing calibration
  python main.py --calibrate        # Force new calibration
  python main.py --fullscreen       # Fullscreen gaze display
  python main.py --grid-rows 4 --grid-cols 4  # More calibration points
        """
    )

    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index')
    parser.add_argument('--cam-width', type=int, default=640,
                        help='Camera width')
    parser.add_argument('--cam-height', type=int, default=480,
                        help='Camera height')
    parser.add_argument('--screen-width', type=int, default=None,
                        help='Screen width (auto-detected if not specified)')
    parser.add_argument('--screen-height', type=int, default=None,
                        help='Screen height (auto-detected if not specified)')
    parser.add_argument('--calibrate', action='store_true',
                        help='Force new calibration')
    parser.add_argument('--calibration-file', type=str, default='calibration.json',
                        help='Calibration data file')
    parser.add_argument('--grid-rows', type=int, default=3,
                        help='Calibration grid rows')
    parser.add_argument('--grid-cols', type=int, default=3,
                        help='Calibration grid columns')
    parser.add_argument('--fullscreen', action='store_true',
                        help='Fullscreen gaze display')

    args = parser.parse_args()
    app = EyeGazeTrackerApp(args)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
