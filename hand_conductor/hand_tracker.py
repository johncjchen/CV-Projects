"""
Hand tracking and gesture analysis using MediaPipe Hands.

Provides:
- Hand landmark detection (21 points per hand)
- Finger state detection (extended/folded)
- Hand velocity and acceleration tracking
- Gesture recognition
"""

import numpy as np
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass
from enum import Enum, auto
from collections import deque
import time


class Finger(Enum):
    """Finger identifiers."""
    THUMB = 0
    INDEX = 1
    MIDDLE = 2
    RING = 3
    PINKY = 4


class HandSide(Enum):
    """Hand side identifier."""
    LEFT = auto()
    RIGHT = auto()


@dataclass
class HandLandmarks:
    """Container for hand landmark data."""
    # All 21 landmarks as (x, y, z) normalized coordinates
    landmarks: np.ndarray  # Shape: (21, 3)

    # Key points extracted
    wrist: np.ndarray
    thumb_tip: np.ndarray
    index_tip: np.ndarray
    middle_tip: np.ndarray
    ring_tip: np.ndarray
    pinky_tip: np.ndarray
    palm_center: np.ndarray

    # Finger states
    fingers_extended: Dict[Finger, bool]

    # Hand properties
    side: HandSide
    confidence: float


@dataclass
class HandMotion:
    """Motion data for a hand."""
    velocity: np.ndarray  # (x, y, z) velocity
    acceleration: np.ndarray  # (x, y, z) acceleration
    speed: float  # Magnitude of velocity
    angular_velocity: float  # Rotation speed


class HandTracker:
    """
    Tracks hands and extracts useful features for gesture control.

    Uses MediaPipe Hands internally and provides:
    - Landmark positions (21 per hand)
    - Finger extension states
    - Velocity/acceleration tracking
    - Simple gesture detection
    """

    # MediaPipe hand landmark indices
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20

    # Fingertip indices
    FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

    # MCP (base knuckle) indices
    FINGER_MCPS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

    def __init__(self, history_length: int = 10, smoothing: float = 0.5):
        """
        Initialize the hand tracker.

        Args:
            history_length: Number of frames to keep for motion analysis
            smoothing: Smoothing factor for velocity calculations
        """
        self.history_length = history_length
        self.smoothing = smoothing

        # History for each hand (left, right)
        self.position_history: Dict[HandSide, deque] = {
            HandSide.LEFT: deque(maxlen=history_length),
            HandSide.RIGHT: deque(maxlen=history_length)
        }
        self.time_history: Dict[HandSide, deque] = {
            HandSide.LEFT: deque(maxlen=history_length),
            HandSide.RIGHT: deque(maxlen=history_length)
        }

        # Smoothed velocities
        self.velocities: Dict[HandSide, np.ndarray] = {
            HandSide.LEFT: np.zeros(3),
            HandSide.RIGHT: np.zeros(3)
        }
        self.accelerations: Dict[HandSide, np.ndarray] = {
            HandSide.LEFT: np.zeros(3),
            HandSide.RIGHT: np.zeros(3)
        }

    def process_landmarks(self, mp_hand_landmarks, handedness,
                          img_width: int, img_height: int) -> HandLandmarks:
        """
        Process MediaPipe hand landmarks into our format.

        Args:
            mp_hand_landmarks: MediaPipe hand landmarks
            handedness: MediaPipe handedness classification
            img_width: Image width
            img_height: Image height

        Returns:
            HandLandmarks object
        """
        # Extract all landmarks
        landmarks = np.array([
            [lm.x, lm.y, lm.z] for lm in mp_hand_landmarks.landmark
        ])

        # Determine hand side (MediaPipe labels are mirrored)
        side = HandSide.RIGHT if handedness.classification[0].label == "Left" else HandSide.LEFT
        confidence = handedness.classification[0].score

        # Extract key points
        wrist = landmarks[self.WRIST]
        thumb_tip = landmarks[self.THUMB_TIP]
        index_tip = landmarks[self.INDEX_TIP]
        middle_tip = landmarks[self.MIDDLE_TIP]
        ring_tip = landmarks[self.RING_TIP]
        pinky_tip = landmarks[self.PINKY_TIP]

        # Calculate palm center (average of wrist and MCP joints)
        palm_points = [self.WRIST, self.INDEX_MCP, self.MIDDLE_MCP, self.RING_MCP, self.PINKY_MCP]
        palm_center = np.mean(landmarks[palm_points], axis=0)

        # Detect finger extension
        fingers_extended = self._detect_finger_extension(landmarks, side)

        return HandLandmarks(
            landmarks=landmarks,
            wrist=wrist,
            thumb_tip=thumb_tip,
            index_tip=index_tip,
            middle_tip=middle_tip,
            ring_tip=ring_tip,
            pinky_tip=pinky_tip,
            palm_center=palm_center,
            fingers_extended=fingers_extended,
            side=side,
            confidence=confidence
        )

    def _detect_finger_extension(self, landmarks: np.ndarray, side: HandSide) -> Dict[Finger, bool]:
        """
        Detect which fingers are extended.

        A finger is considered extended if its tip is farther from the wrist
        than its MCP joint, in the direction perpendicular to the palm.
        """
        wrist = landmarks[self.WRIST]
        extended = {}

        # Thumb: special case - compare tip to IP joint
        thumb_tip = landmarks[self.THUMB_TIP]
        thumb_ip = landmarks[self.THUMB_IP]
        thumb_mcp = landmarks[self.THUMB_MCP]

        # Thumb is extended if tip is farther from palm than IP
        if side == HandSide.RIGHT:
            extended[Finger.THUMB] = thumb_tip[0] < thumb_ip[0]
        else:
            extended[Finger.THUMB] = thumb_tip[0] > thumb_ip[0]

        # Other fingers: tip should be above (lower y) than PIP when extended
        for finger, tip_idx, pip_idx in [
            (Finger.INDEX, self.INDEX_TIP, self.INDEX_PIP),
            (Finger.MIDDLE, self.MIDDLE_TIP, self.MIDDLE_PIP),
            (Finger.RING, self.RING_TIP, self.RING_PIP),
            (Finger.PINKY, self.PINKY_TIP, self.PINKY_PIP)
        ]:
            tip = landmarks[tip_idx]
            pip = landmarks[pip_idx]
            extended[finger] = tip[1] < pip[1]

        return extended

    def update_motion(self, hand: HandLandmarks) -> HandMotion:
        """
        Update motion tracking for a hand.

        Args:
            hand: Current hand landmarks

        Returns:
            HandMotion with velocity and acceleration
        """
        current_time = time.time()
        current_pos = hand.palm_center.copy()
        side = hand.side

        # Add to history
        self.position_history[side].append(current_pos)
        self.time_history[side].append(current_time)

        # Calculate velocity if we have history
        velocity = np.zeros(3)
        acceleration = np.zeros(3)

        if len(self.position_history[side]) >= 2:
            # Use recent positions for velocity
            positions = np.array(list(self.position_history[side]))
            times = np.array(list(self.time_history[side]))

            if len(positions) >= 2:
                dt = times[-1] - times[-2]
                if dt > 0:
                    raw_velocity = (positions[-1] - positions[-2]) / dt

                    # Smooth velocity
                    velocity = self.smoothing * self.velocities[side] + (1 - self.smoothing) * raw_velocity

                    # Calculate acceleration
                    raw_acceleration = (velocity - self.velocities[side]) / dt
                    acceleration = self.smoothing * self.accelerations[side] + (1 - self.smoothing) * raw_acceleration

        self.velocities[side] = velocity
        self.accelerations[side] = acceleration

        # Calculate angular velocity (rotation around z-axis)
        angular_velocity = 0.0
        if len(self.position_history[side]) >= 3:
            positions = np.array(list(self.position_history[side]))[-3:]
            times = np.array(list(self.time_history[side]))[-3:]

            # Estimate rotation from position changes
            v1 = positions[1] - positions[0]
            v2 = positions[2] - positions[1]
            if np.linalg.norm(v1[:2]) > 0.001 and np.linalg.norm(v2[:2]) > 0.001:
                angle = np.arctan2(v2[1], v2[0]) - np.arctan2(v1[1], v1[0])
                dt = times[-1] - times[0]
                if dt > 0:
                    angular_velocity = angle / dt

        return HandMotion(
            velocity=velocity,
            acceleration=acceleration,
            speed=float(np.linalg.norm(velocity)),
            angular_velocity=angular_velocity
        )

    def count_extended_fingers(self, hand: HandLandmarks) -> int:
        """Count number of extended fingers."""
        return sum(1 for extended in hand.fingers_extended.values() if extended)

    def detect_pinch(self, hand: HandLandmarks, threshold: float = 0.05) -> Tuple[bool, float]:
        """
        Detect pinch gesture (thumb to index finger).

        Returns:
            (is_pinching, pinch_distance)
        """
        distance = np.linalg.norm(hand.thumb_tip - hand.index_tip)
        return distance < threshold, float(distance)

    def detect_fist(self, hand: HandLandmarks) -> bool:
        """Detect fist gesture (all fingers folded)."""
        return self.count_extended_fingers(hand) == 0

    def detect_open_palm(self, hand: HandLandmarks) -> bool:
        """Detect open palm gesture (all fingers extended)."""
        return self.count_extended_fingers(hand) == 5

    def detect_pointing(self, hand: HandLandmarks) -> bool:
        """Detect pointing gesture (only index finger extended)."""
        return (hand.fingers_extended[Finger.INDEX] and
                not hand.fingers_extended[Finger.MIDDLE] and
                not hand.fingers_extended[Finger.RING] and
                not hand.fingers_extended[Finger.PINKY])

    def get_pointing_direction(self, hand: HandLandmarks) -> np.ndarray:
        """Get the direction the index finger is pointing."""
        direction = hand.index_tip - hand.landmarks[self.INDEX_MCP]
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm
        return direction
