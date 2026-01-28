"""
Gaze direction detector using MediaPipe Face Mesh.

Determines if the user is looking at the screen or away (down at phone, etc.)
by analyzing iris position relative to eye boundaries.
"""

import numpy as np
from typing import Optional, Tuple, Dict
from dataclasses import dataclass
from enum import Enum


class GazeDirection(Enum):
    """Possible gaze directions."""
    CENTER = "center"      # Looking at screen
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"          # Looking down (at phone)
    UNKNOWN = "unknown"


@dataclass
class GazeResult:
    """Result of gaze detection."""
    direction: GazeDirection
    looking_at_screen: bool
    confidence: float
    iris_position: Tuple[float, float]  # Normalized (-1 to 1) for horizontal/vertical
    head_pose: Optional[Tuple[float, float, float]] = None  # pitch, yaw, roll


class GazeDetector:
    """
    Detects gaze direction from MediaPipe Face Mesh landmarks.

    Uses iris position relative to eye corners to determine where the user is looking.
    Also incorporates head pose estimation for better accuracy.
    """

    # MediaPipe Face Mesh landmark indices
    # Left eye corners
    LEFT_EYE_INNER = 133
    LEFT_EYE_OUTER = 33
    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145

    # Right eye corners
    RIGHT_EYE_INNER = 362
    RIGHT_EYE_OUTER = 263
    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374

    # Iris landmarks (available with refine_landmarks=True)
    LEFT_IRIS_CENTER = 468
    RIGHT_IRIS_CENTER = 473

    # Face reference points for head pose
    NOSE_TIP = 1
    CHIN = 152
    LEFT_EYE_LEFT_CORNER = 33
    RIGHT_EYE_RIGHT_CORNER = 263
    LEFT_MOUTH_CORNER = 61
    RIGHT_MOUTH_CORNER = 291

    def __init__(self,
                 horizontal_threshold: float = 0.25,
                 vertical_threshold: float = 0.20,
                 head_pitch_threshold: float = 15.0,
                 head_yaw_threshold: float = 25.0):
        """
        Initialize the gaze detector.

        Args:
            horizontal_threshold: How far iris must move horizontally to be "looking away"
            vertical_threshold: How far iris must move vertically to be "looking away"
            head_pitch_threshold: Head tilt (degrees) threshold for looking up/down
            head_yaw_threshold: Head turn (degrees) threshold for looking left/right
        """
        self.horizontal_threshold = horizontal_threshold
        self.vertical_threshold = vertical_threshold
        self.head_pitch_threshold = head_pitch_threshold
        self.head_yaw_threshold = head_yaw_threshold

        # Smoothing
        self.smoothing_factor = 0.3
        self.last_iris_pos = (0.0, 0.0)

    def _get_landmark_point(self, landmarks, idx: int, img_w: int, img_h: int) -> np.ndarray:
        """Get landmark as numpy array in pixel coordinates."""
        lm = landmarks.landmark[idx]
        return np.array([lm.x * img_w, lm.y * img_h, lm.z * img_w])

    def _calculate_iris_position(self, landmarks, img_w: int, img_h: int) -> Tuple[float, float]:
        """
        Calculate normalized iris position within the eye.

        Returns (horizontal, vertical) where:
        - horizontal: -1 = looking left, 0 = center, 1 = looking right
        - vertical: -1 = looking up, 0 = center, 1 = looking down
        """
        # Get eye corners and iris centers for both eyes
        left_inner = self._get_landmark_point(landmarks, self.LEFT_EYE_INNER, img_w, img_h)
        left_outer = self._get_landmark_point(landmarks, self.LEFT_EYE_OUTER, img_w, img_h)
        left_top = self._get_landmark_point(landmarks, self.LEFT_EYE_TOP, img_w, img_h)
        left_bottom = self._get_landmark_point(landmarks, self.LEFT_EYE_BOTTOM, img_w, img_h)
        left_iris = self._get_landmark_point(landmarks, self.LEFT_IRIS_CENTER, img_w, img_h)

        right_inner = self._get_landmark_point(landmarks, self.RIGHT_EYE_INNER, img_w, img_h)
        right_outer = self._get_landmark_point(landmarks, self.RIGHT_EYE_OUTER, img_w, img_h)
        right_top = self._get_landmark_point(landmarks, self.RIGHT_EYE_TOP, img_w, img_h)
        right_bottom = self._get_landmark_point(landmarks, self.RIGHT_EYE_BOTTOM, img_w, img_h)
        right_iris = self._get_landmark_point(landmarks, self.RIGHT_IRIS_CENTER, img_w, img_h)

        # Calculate horizontal position for each eye
        # Left eye: inner is right side, outer is left side
        left_eye_width = np.linalg.norm(left_inner[:2] - left_outer[:2])
        left_eye_center_x = (left_inner[0] + left_outer[0]) / 2
        left_horiz = (left_iris[0] - left_eye_center_x) / (left_eye_width / 2 + 1e-6)

        # Right eye: inner is left side, outer is right side
        right_eye_width = np.linalg.norm(right_inner[:2] - right_outer[:2])
        right_eye_center_x = (right_inner[0] + right_outer[0]) / 2
        right_horiz = (right_iris[0] - right_eye_center_x) / (right_eye_width / 2 + 1e-6)

        # Average horizontal position (both eyes should agree)
        horizontal = (left_horiz + right_horiz) / 2

        # Calculate vertical position for each eye
        left_eye_height = np.linalg.norm(left_top[:2] - left_bottom[:2])
        left_eye_center_y = (left_top[1] + left_bottom[1]) / 2
        left_vert = (left_iris[1] - left_eye_center_y) / (left_eye_height / 2 + 1e-6)

        right_eye_height = np.linalg.norm(right_top[:2] - right_bottom[:2])
        right_eye_center_y = (right_top[1] + right_bottom[1]) / 2
        right_vert = (right_iris[1] - right_eye_center_y) / (right_eye_height / 2 + 1e-6)

        # Average vertical position
        vertical = (left_vert + right_vert) / 2

        # Apply smoothing
        horizontal = self.smoothing_factor * horizontal + (1 - self.smoothing_factor) * self.last_iris_pos[0]
        vertical = self.smoothing_factor * vertical + (1 - self.smoothing_factor) * self.last_iris_pos[1]
        self.last_iris_pos = (horizontal, vertical)

        return horizontal, vertical

    def _estimate_head_pose(self, landmarks, img_w: int, img_h: int) -> Tuple[float, float, float]:
        """
        Estimate head pose (pitch, yaw, roll) from face landmarks.

        Returns approximate angles in degrees.
        """
        # Get key face points
        nose = self._get_landmark_point(landmarks, self.NOSE_TIP, img_w, img_h)
        chin = self._get_landmark_point(landmarks, self.CHIN, img_w, img_h)
        left_eye = self._get_landmark_point(landmarks, self.LEFT_EYE_LEFT_CORNER, img_w, img_h)
        right_eye = self._get_landmark_point(landmarks, self.RIGHT_EYE_RIGHT_CORNER, img_w, img_h)

        # Yaw: horizontal face turn (use eye positions)
        eye_center = (left_eye + right_eye) / 2
        face_width = np.linalg.norm(left_eye[:2] - right_eye[:2])
        nose_offset = nose[0] - eye_center[0]
        yaw = np.degrees(np.arcsin(np.clip(nose_offset / (face_width / 2 + 1e-6), -1, 1)))

        # Pitch: vertical face tilt (use nose-chin relationship)
        face_height = np.linalg.norm(nose[:2] - chin[:2])
        # Use z-depth difference as proxy for pitch
        pitch = np.degrees(np.arctan2(nose[2] - chin[2], face_height + 1e-6)) * 2

        # Roll: head tilt (use eye line angle)
        eye_angle = np.degrees(np.arctan2(right_eye[1] - left_eye[1],
                                          right_eye[0] - left_eye[0]))
        roll = eye_angle

        return pitch, yaw, roll

    def detect(self, landmarks, img_w: int, img_h: int) -> GazeResult:
        """
        Detect gaze direction from face mesh landmarks.

        Args:
            landmarks: MediaPipe face landmarks
            img_w: Image width
            img_h: Image height

        Returns:
            GazeResult with direction and confidence
        """
        if landmarks is None:
            return GazeResult(
                direction=GazeDirection.UNKNOWN,
                looking_at_screen=False,
                confidence=0.0,
                iris_position=(0.0, 0.0)
            )

        # Calculate iris position
        horiz, vert = self._calculate_iris_position(landmarks, img_w, img_h)

        # Estimate head pose
        pitch, yaw, roll = self._estimate_head_pose(landmarks, img_w, img_h)

        # Determine gaze direction
        direction = GazeDirection.CENTER
        looking_at_screen = True

        # Check vertical (most important for detecting looking at phone)
        if vert > self.vertical_threshold or pitch > self.head_pitch_threshold:
            direction = GazeDirection.DOWN
            looking_at_screen = False
        elif vert < -self.vertical_threshold or pitch < -self.head_pitch_threshold:
            direction = GazeDirection.UP
            looking_at_screen = False

        # Check horizontal
        if horiz < -self.horizontal_threshold or yaw < -self.head_yaw_threshold:
            direction = GazeDirection.LEFT
            looking_at_screen = False
        elif horiz > self.horizontal_threshold or yaw > self.head_yaw_threshold:
            direction = GazeDirection.RIGHT
            looking_at_screen = False

        # Calculate confidence based on how clearly we can determine direction
        if direction == GazeDirection.CENTER:
            # Confidence is high when clearly centered
            confidence = 1.0 - max(abs(horiz), abs(vert)) / max(self.horizontal_threshold, self.vertical_threshold)
        else:
            # Confidence based on how far from threshold
            horiz_conf = abs(horiz) / self.horizontal_threshold if abs(horiz) > self.horizontal_threshold else 0
            vert_conf = abs(vert) / self.vertical_threshold if abs(vert) > self.vertical_threshold else 0
            confidence = min(1.0, max(horiz_conf, vert_conf))

        confidence = max(0.0, min(1.0, confidence))

        return GazeResult(
            direction=direction,
            looking_at_screen=looking_at_screen,
            confidence=confidence,
            iris_position=(horiz, vert),
            head_pose=(pitch, yaw, roll)
        )
