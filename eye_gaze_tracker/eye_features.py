"""
Eye feature extraction from MediaPipe Face Mesh.

Extracts normalized iris positions and head pose for gaze estimation.
"""

import numpy as np
from typing import Optional, Tuple, List


class EyeFeatureExtractor:
    """
    Extracts eye features from MediaPipe Face Mesh landmarks.

    Features extracted:
    - Left iris position (normalized within eye)
    - Right iris position (normalized within eye)
    - Head pose (pitch, yaw, roll)
    """

    # MediaPipe Face Mesh landmark indices
    LEFT_EYE_INNER = 133
    LEFT_EYE_OUTER = 33
    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145
    LEFT_IRIS_CENTER = 468

    RIGHT_EYE_INNER = 362
    RIGHT_EYE_OUTER = 263
    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374
    RIGHT_IRIS_CENTER = 473

    # Head pose landmarks
    NOSE_TIP = 1
    CHIN = 152
    LEFT_CHEEK = 234
    RIGHT_CHEEK = 454

    def __init__(self, smoothing_factor: float = 0.5):
        """
        Initialize the feature extractor.

        Args:
            smoothing_factor: Temporal smoothing (0 = no smoothing, 1 = full smoothing)
        """
        self.smoothing_factor = smoothing_factor
        self.last_features: Optional[List[float]] = None

    def _get_point(self, landmarks, idx: int, w: int, h: int) -> np.ndarray:
        """Get landmark point in pixel coordinates."""
        lm = landmarks.landmark[idx]
        return np.array([lm.x * w, lm.y * h, lm.z * w])

    def _extract_iris_position(self, landmarks, w: int, h: int,
                                is_left: bool) -> Tuple[float, float]:
        """
        Extract normalized iris position within the eye.

        Returns (x, y) where:
        - x: -1 (looking left) to 1 (looking right)
        - y: -1 (looking up) to 1 (looking down)
        """
        if is_left:
            inner = self._get_point(landmarks, self.LEFT_EYE_INNER, w, h)
            outer = self._get_point(landmarks, self.LEFT_EYE_OUTER, w, h)
            top = self._get_point(landmarks, self.LEFT_EYE_TOP, w, h)
            bottom = self._get_point(landmarks, self.LEFT_EYE_BOTTOM, w, h)
            iris = self._get_point(landmarks, self.LEFT_IRIS_CENTER, w, h)
        else:
            inner = self._get_point(landmarks, self.RIGHT_EYE_INNER, w, h)
            outer = self._get_point(landmarks, self.RIGHT_EYE_OUTER, w, h)
            top = self._get_point(landmarks, self.RIGHT_EYE_TOP, w, h)
            bottom = self._get_point(landmarks, self.RIGHT_EYE_BOTTOM, w, h)
            iris = self._get_point(landmarks, self.RIGHT_IRIS_CENTER, w, h)

        # Eye center and dimensions
        eye_center_x = (inner[0] + outer[0]) / 2
        eye_center_y = (top[1] + bottom[1]) / 2
        eye_width = np.linalg.norm(inner[:2] - outer[:2])
        eye_height = np.linalg.norm(top[:2] - bottom[:2])

        # Normalized position
        norm_x = (iris[0] - eye_center_x) / (eye_width / 2 + 1e-6)
        norm_y = (iris[1] - eye_center_y) / (eye_height / 2 + 1e-6)

        return norm_x, norm_y

    def _estimate_head_pose(self, landmarks, w: int, h: int) -> Tuple[float, float, float]:
        """
        Estimate head pose angles.

        Returns (pitch, yaw, roll) in normalized values (-1 to 1).
        """
        nose = self._get_point(landmarks, self.NOSE_TIP, w, h)
        chin = self._get_point(landmarks, self.CHIN, w, h)
        left_cheek = self._get_point(landmarks, self.LEFT_CHEEK, w, h)
        right_cheek = self._get_point(landmarks, self.RIGHT_CHEEK, w, h)

        # Face center
        face_center = (left_cheek + right_cheek) / 2
        face_width = np.linalg.norm(left_cheek[:2] - right_cheek[:2])
        face_height = np.linalg.norm(nose[:2] - chin[:2])

        # Yaw: nose offset from center
        yaw = (nose[0] - face_center[0]) / (face_width / 2 + 1e-6)

        # Pitch: use nose Z depth relative to face plane
        pitch = (nose[2] - face_center[2]) / (face_height / 4 + 1e-6)

        # Roll: angle of eye line
        left_eye = self._get_point(landmarks, self.LEFT_EYE_OUTER, w, h)
        right_eye = self._get_point(landmarks, self.RIGHT_EYE_OUTER, w, h)
        roll = (right_eye[1] - left_eye[1]) / (face_width / 2 + 1e-6)

        # Clip to reasonable range
        yaw = np.clip(yaw, -1, 1)
        pitch = np.clip(pitch, -1, 1)
        roll = np.clip(roll, -1, 1)

        return pitch, yaw, roll

    def extract(self, landmarks, w: int, h: int) -> Optional[List[float]]:
        """
        Extract all eye features from face landmarks.

        Args:
            landmarks: MediaPipe face landmarks
            w: Image width
            h: Image height

        Returns:
            List of features: [left_iris_x, left_iris_y, right_iris_x, right_iris_y,
                              head_pitch, head_yaw, head_roll]
            Returns None if extraction fails.
        """
        if landmarks is None:
            return None

        try:
            # Extract iris positions
            left_x, left_y = self._extract_iris_position(landmarks, w, h, is_left=True)
            right_x, right_y = self._extract_iris_position(landmarks, w, h, is_left=False)

            # Extract head pose
            pitch, yaw, roll = self._estimate_head_pose(landmarks, w, h)

            features = [left_x, left_y, right_x, right_y, pitch, yaw, roll]

            # Apply smoothing
            if self.last_features is not None and self.smoothing_factor > 0:
                features = [
                    self.smoothing_factor * last + (1 - self.smoothing_factor) * curr
                    for last, curr in zip(self.last_features, features)
                ]

            self.last_features = features
            return features

        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None

    def get_gaze_visualization_data(self, landmarks, w: int, h: int) -> dict:
        """
        Get data needed for visualizing gaze direction.

        Returns dict with eye positions and iris positions in pixel coordinates.
        """
        result = {}

        try:
            # Left eye
            left_inner = self._get_point(landmarks, self.LEFT_EYE_INNER, w, h)
            left_outer = self._get_point(landmarks, self.LEFT_EYE_OUTER, w, h)
            left_iris = self._get_point(landmarks, self.LEFT_IRIS_CENTER, w, h)

            result['left_eye_center'] = ((left_inner[:2] + left_outer[:2]) / 2).astype(int).tolist()
            result['left_iris'] = left_iris[:2].astype(int).tolist()

            # Right eye
            right_inner = self._get_point(landmarks, self.RIGHT_EYE_INNER, w, h)
            right_outer = self._get_point(landmarks, self.RIGHT_EYE_OUTER, w, h)
            right_iris = self._get_point(landmarks, self.RIGHT_IRIS_CENTER, w, h)

            result['right_eye_center'] = ((right_inner[:2] + right_outer[:2]) / 2).astype(int).tolist()
            result['right_iris'] = right_iris[:2].astype(int).tolist()

        except Exception:
            pass

        return result
