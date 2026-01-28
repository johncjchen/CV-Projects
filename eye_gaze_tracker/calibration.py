"""
Calibration system for eye gaze tracking.

Uses polynomial regression to map eye features to screen coordinates.
"""

import numpy as np
import json
import os
from typing import List, Tuple, Optional
from dataclasses import dataclass, asdict
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge


@dataclass
class CalibrationPoint:
    """A single calibration point."""
    screen_x: float  # Target screen position (normalized 0-1)
    screen_y: float
    eye_features: List[float]  # Collected eye features at this point


@dataclass
class CalibrationData:
    """Complete calibration data."""
    points: List[CalibrationPoint]
    screen_width: int
    screen_height: int
    timestamp: str


class GazeCalibrator:
    """
    Calibrates eye tracking by learning the mapping from eye features
    to screen coordinates.

    Eye features include:
    - Left iris position (normalized x, y within eye)
    - Right iris position (normalized x, y within eye)
    - Head pose (pitch, yaw, roll)

    Uses polynomial regression for the mapping.
    """

    def __init__(self, polynomial_degree: int = 2):
        """
        Initialize the calibrator.

        Args:
            polynomial_degree: Degree of polynomial features (2 or 3 recommended)
        """
        self.polynomial_degree = polynomial_degree
        self.poly_features = PolynomialFeatures(degree=polynomial_degree, include_bias=True)
        self.model_x: Optional[Ridge] = None
        self.model_y: Optional[Ridge] = None
        self.calibration_data: Optional[CalibrationData] = None
        self.is_calibrated = False

        # For collecting samples during calibration
        self.current_samples: List[List[float]] = []

    def start_point_collection(self):
        """Start collecting samples for a calibration point."""
        self.current_samples = []

    def add_sample(self, eye_features: List[float]):
        """
        Add a sample during calibration point collection.

        Args:
            eye_features: [left_iris_x, left_iris_y, right_iris_x, right_iris_y,
                          head_pitch, head_yaw, head_roll]
        """
        if len(eye_features) >= 7:
            self.current_samples.append(eye_features[:7])

    def finish_point_collection(self) -> Optional[List[float]]:
        """
        Finish collecting samples and return the averaged features.

        Returns:
            Averaged eye features, or None if insufficient samples
        """
        if len(self.current_samples) < 5:
            return None

        # Remove outliers using IQR
        samples = np.array(self.current_samples)

        # Simple outlier removal - use median
        median_features = np.median(samples, axis=0).tolist()

        self.current_samples = []
        return median_features

    def calibrate(self, points: List[CalibrationPoint]) -> bool:
        """
        Perform calibration using collected points.

        Args:
            points: List of calibration points with screen positions and eye features

        Returns:
            True if calibration succeeded
        """
        if len(points) < 5:
            print("Need at least 5 calibration points")
            return False

        # Extract features and targets
        X = np.array([p.eye_features for p in points])
        y_x = np.array([p.screen_x for p in points])
        y_y = np.array([p.screen_y for p in points])

        # Create polynomial features
        X_poly = self.poly_features.fit_transform(X)

        # Train regression models
        self.model_x = Ridge(alpha=1.0)
        self.model_y = Ridge(alpha=1.0)

        self.model_x.fit(X_poly, y_x)
        self.model_y.fit(X_poly, y_y)

        # Calculate training error
        pred_x = self.model_x.predict(X_poly)
        pred_y = self.model_y.predict(X_poly)

        error_x = np.sqrt(np.mean((pred_x - y_x) ** 2))
        error_y = np.sqrt(np.mean((pred_y - y_y) ** 2))

        print(f"Calibration complete. RMSE: x={error_x:.4f}, y={error_y:.4f}")

        self.is_calibrated = True
        return True

    def predict(self, eye_features: List[float]) -> Optional[Tuple[float, float]]:
        """
        Predict screen coordinates from eye features.

        Args:
            eye_features: Current eye features

        Returns:
            (screen_x, screen_y) normalized 0-1, or None if not calibrated
        """
        if not self.is_calibrated or self.model_x is None or self.model_y is None:
            return None

        X = np.array([eye_features[:7]])
        X_poly = self.poly_features.transform(X)

        pred_x = float(self.model_x.predict(X_poly)[0])
        pred_y = float(self.model_y.predict(X_poly)[0])

        # Clamp to valid range
        pred_x = max(0.0, min(1.0, pred_x))
        pred_y = max(0.0, min(1.0, pred_y))

        return pred_x, pred_y

    def save(self, filepath: str, calibration_data: CalibrationData):
        """Save calibration data and model parameters."""
        data = {
            'calibration_data': {
                'points': [asdict(p) for p in calibration_data.points],
                'screen_width': calibration_data.screen_width,
                'screen_height': calibration_data.screen_height,
                'timestamp': calibration_data.timestamp
            },
            'polynomial_degree': self.polynomial_degree,
            'model_x_coef': self.model_x.coef_.tolist() if self.model_x else None,
            'model_x_intercept': float(self.model_x.intercept_) if self.model_x else None,
            'model_y_coef': self.model_y.coef_.tolist() if self.model_y else None,
            'model_y_intercept': float(self.model_y.intercept_) if self.model_y else None
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Calibration saved to {filepath}")

    def load(self, filepath: str) -> bool:
        """Load calibration data and reconstruct models."""
        if not os.path.exists(filepath):
            return False

        try:
            with open(filepath, 'r') as f:
                data = json.load(f)

            self.polynomial_degree = data['polynomial_degree']
            self.poly_features = PolynomialFeatures(degree=self.polynomial_degree, include_bias=True)

            # Reconstruct calibration points to fit poly_features
            points_data = data['calibration_data']['points']
            points = [CalibrationPoint(**p) for p in points_data]

            X = np.array([p.eye_features for p in points])
            self.poly_features.fit(X)

            # Reconstruct models
            self.model_x = Ridge(alpha=1.0)
            self.model_y = Ridge(alpha=1.0)

            # Manually set coefficients
            self.model_x.coef_ = np.array(data['model_x_coef'])
            self.model_x.intercept_ = data['model_x_intercept']
            self.model_y.coef_ = np.array(data['model_y_coef'])
            self.model_y.intercept_ = data['model_y_intercept']

            self.is_calibrated = True
            print(f"Calibration loaded from {filepath}")
            return True

        except Exception as e:
            print(f"Failed to load calibration: {e}")
            return False


def generate_calibration_grid(rows: int = 3, cols: int = 3,
                               margin: float = 0.1) -> List[Tuple[float, float]]:
    """
    Generate calibration target positions.

    Args:
        rows: Number of rows in the grid
        cols: Number of columns in the grid
        margin: Margin from screen edges (0-0.5)

    Returns:
        List of (x, y) positions normalized 0-1
    """
    points = []
    for r in range(rows):
        for c in range(cols):
            x = margin + (1 - 2 * margin) * c / (cols - 1) if cols > 1 else 0.5
            y = margin + (1 - 2 * margin) * r / (rows - 1) if rows > 1 else 0.5
            points.append((x, y))

    return points
