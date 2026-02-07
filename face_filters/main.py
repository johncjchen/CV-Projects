#!/usr/bin/env python3
"""
Face Filters - AR Face Effects with MediaPipe

Apply fun AR filters to your face in real-time using MediaPipe Face Mesh.

Usage:
    python main.py [options]

Filters:
    1. Sunglasses - Cool shades over your eyes
    2. Mustache - Classic handlebar mustache
    3. Cat Ears - Cute cat ears on top
    4. Clown Nose - Red clown nose
    5. Devil Horns - Spooky devil horns
    6. Blur Background - Keep face sharp, blur the rest
    7. Cartoon - Cartoon/comic book effect
    8. Rainbow - Rainbow face paint

Controls:
    1-8: Switch filters
    Q/ESC: Quit
    SPACE: Toggle filter on/off
    S: Save screenshot
    F: Toggle fullscreen
    M: Toggle face mesh visualization
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import sys
import os
import time
from datetime import datetime

# Add parent to path for shared modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from shared.camera import Camera, get_screen_resolution
except ImportError:
    # Fallback if shared module not available
    Camera = None


class FaceFiltersApp:
    """Face filters application using MediaPipe Face Mesh."""
    
    # Filter constants
    FILTER_SUNGLASSES = 1
    FILTER_MUSTACHE = 2
    FILTER_CAT_EARS = 3
    FILTER_CLOWN_NOSE = 4
    FILTER_DEVIL_HORNS = 5
    FILTER_BLUR_BG = 6
    FILTER_CARTOON = 7
    FILTER_RAINBOW = 8
    
    FILTER_NAMES = {
        1: "Sunglasses",
        2: "Mustache", 
        3: "Cat Ears",
        4: "Clown Nose",
        5: "Devil Horns",
        6: "Blur Background",
        7: "Cartoon",
        8: "Rainbow Paint"
    }
    
    # Key face mesh landmarks
    # Eyes
    LEFT_EYE_CENTER = 468  # or approximate with 159
    RIGHT_EYE_CENTER = 473  # or approximate with 386
    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    RIGHT_EYE_OUTER = 263
    RIGHT_EYE_INNER = 362
    
    # Nose
    NOSE_TIP = 4
    NOSE_BOTTOM = 2
    
    # Mouth
    UPPER_LIP_CENTER = 0
    LOWER_LIP_CENTER = 17
    MOUTH_LEFT = 61
    MOUTH_RIGHT = 291
    
    # Face outline
    FOREHEAD_CENTER = 10
    CHIN = 152
    LEFT_CHEEK = 234
    RIGHT_CHEEK = 454
    
    def __init__(self, camera_id=0, fullscreen=False):
        """Initialize the face filters app."""
        self.camera_id = camera_id
        self.fullscreen = fullscreen
        
        # MediaPipe setup
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.mp_selfie_segmentation = mp.solutions.selfie_segmentation
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.selfie_seg = self.mp_selfie_segmentation.SelfieSegmentation(
            model_selection=1
        )
        
        # State
        self.current_filter = self.FILTER_SUNGLASSES
        self.filter_enabled = True
        self.show_mesh = False
        self.running = True
        
        # Window
        self.window_name = "Face Filters"
        
    def get_landmark_point(self, landmarks, idx, frame_shape):
        """Get (x, y) coordinates for a landmark."""
        h, w = frame_shape[:2]
        lm = landmarks.landmark[idx]
        return int(lm.x * w), int(lm.y * h)
    
    def draw_sunglasses(self, frame, landmarks):
        """Draw sunglasses over eyes."""
        h, w = frame.shape[:2]
        
        # Get eye positions
        left_outer = self.get_landmark_point(landmarks, self.LEFT_EYE_OUTER, frame.shape)
        left_inner = self.get_landmark_point(landmarks, self.LEFT_EYE_INNER, frame.shape)
        right_outer = self.get_landmark_point(landmarks, self.RIGHT_EYE_OUTER, frame.shape)
        right_inner = self.get_landmark_point(landmarks, self.RIGHT_EYE_INNER, frame.shape)
        
        # Calculate lens dimensions
        left_center = ((left_outer[0] + left_inner[0]) // 2, (left_outer[1] + left_inner[1]) // 2)
        right_center = ((right_outer[0] + right_inner[0]) // 2, (right_outer[1] + right_inner[1]) // 2)
        
        eye_width = abs(left_inner[0] - left_outer[0])
        lens_w = int(eye_width * 1.5)
        lens_h = int(eye_width * 0.8)
        
        # Draw lenses (dark ellipses)
        overlay = frame.copy()
        cv2.ellipse(overlay, left_center, (lens_w // 2, lens_h // 2), 0, 0, 360, (20, 20, 20), -1)
        cv2.ellipse(overlay, right_center, (lens_w // 2, lens_h // 2), 0, 0, 360, (20, 20, 20), -1)
        
        # Lens border
        cv2.ellipse(overlay, left_center, (lens_w // 2, lens_h // 2), 0, 0, 360, (50, 50, 50), 3)
        cv2.ellipse(overlay, right_center, (lens_w // 2, lens_h // 2), 0, 0, 360, (50, 50, 50), 3)
        
        # Bridge
        cv2.line(overlay, 
                (left_center[0] + lens_w // 2, left_center[1]),
                (right_center[0] - lens_w // 2, right_center[1]),
                (50, 50, 50), 4)
        
        # Temples (arms)
        temple_len = int(eye_width * 0.8)
        cv2.line(overlay, 
                (left_center[0] - lens_w // 2, left_center[1]),
                (left_center[0] - lens_w // 2 - temple_len, left_center[1] - 5),
                (50, 50, 50), 4)
        cv2.line(overlay,
                (right_center[0] + lens_w // 2, right_center[1]),
                (right_center[0] + lens_w // 2 + temple_len, right_center[1] - 5),
                (50, 50, 50), 4)
        
        # Blend
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
    def draw_mustache(self, frame, landmarks):
        """Draw a mustache under the nose."""
        nose_bottom = self.get_landmark_point(landmarks, self.NOSE_BOTTOM, frame.shape)
        mouth_left = self.get_landmark_point(landmarks, self.MOUTH_LEFT, frame.shape)
        mouth_right = self.get_landmark_point(landmarks, self.MOUTH_RIGHT, frame.shape)
        upper_lip = self.get_landmark_point(landmarks, self.UPPER_LIP_CENTER, frame.shape)
        
        # Mustache center between nose and upper lip
        center_y = (nose_bottom[1] + upper_lip[1]) // 2
        center_x = nose_bottom[0]
        
        width = abs(mouth_right[0] - mouth_left[0])
        height = int(width * 0.3)
        
        # Draw handlebar mustache
        overlay = frame.copy()
        
        # Main body
        pts = np.array([
            [center_x - width // 2, center_y],
            [center_x - width // 4, center_y - height // 2],
            [center_x, center_y - height // 3],
            [center_x + width // 4, center_y - height // 2],
            [center_x + width // 2, center_y],
            [center_x + width // 4, center_y + height // 3],
            [center_x, center_y + height // 4],
            [center_x - width // 4, center_y + height // 3],
        ], np.int32)
        
        cv2.fillPoly(overlay, [pts], (30, 30, 30))
        
        # Curly ends
        curl_radius = height // 2
        cv2.circle(overlay, (center_x - width // 2 - curl_radius // 2, center_y - curl_radius // 2), 
                  curl_radius, (30, 30, 30), -1)
        cv2.circle(overlay, (center_x + width // 2 + curl_radius // 2, center_y - curl_radius // 2),
                  curl_radius, (30, 30, 30), -1)
        
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
    def draw_cat_ears(self, frame, landmarks):
        """Draw cat ears on top of head."""
        forehead = self.get_landmark_point(landmarks, self.FOREHEAD_CENTER, frame.shape)
        left_cheek = self.get_landmark_point(landmarks, self.LEFT_CHEEK, frame.shape)
        right_cheek = self.get_landmark_point(landmarks, self.RIGHT_CHEEK, frame.shape)
        
        face_width = abs(right_cheek[0] - left_cheek[0])
        ear_size = int(face_width * 0.35)
        
        overlay = frame.copy()
        
        # Left ear
        left_ear_base = (forehead[0] - face_width // 3, forehead[1] - ear_size // 4)
        left_ear_pts = np.array([
            [left_ear_base[0] - ear_size // 2, left_ear_base[1]],
            [left_ear_base[0], left_ear_base[1] - ear_size],
            [left_ear_base[0] + ear_size // 2, left_ear_base[1]],
        ], np.int32)
        cv2.fillPoly(overlay, [left_ear_pts], (80, 80, 80))
        
        # Inner left ear (pink)
        inner_pts = np.array([
            [left_ear_base[0] - ear_size // 4, left_ear_base[1] - ear_size // 6],
            [left_ear_base[0], left_ear_base[1] - ear_size * 2 // 3],
            [left_ear_base[0] + ear_size // 4, left_ear_base[1] - ear_size // 6],
        ], np.int32)
        cv2.fillPoly(overlay, [inner_pts], (180, 130, 200))
        
        # Right ear
        right_ear_base = (forehead[0] + face_width // 3, forehead[1] - ear_size // 4)
        right_ear_pts = np.array([
            [right_ear_base[0] - ear_size // 2, right_ear_base[1]],
            [right_ear_base[0], right_ear_base[1] - ear_size],
            [right_ear_base[0] + ear_size // 2, right_ear_base[1]],
        ], np.int32)
        cv2.fillPoly(overlay, [right_ear_pts], (80, 80, 80))
        
        # Inner right ear
        inner_pts = np.array([
            [right_ear_base[0] - ear_size // 4, right_ear_base[1] - ear_size // 6],
            [right_ear_base[0], right_ear_base[1] - ear_size * 2 // 3],
            [right_ear_base[0] + ear_size // 4, right_ear_base[1] - ear_size // 6],
        ], np.int32)
        cv2.fillPoly(overlay, [inner_pts], (180, 130, 200))
        
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
    def draw_clown_nose(self, frame, landmarks):
        """Draw a red clown nose."""
        nose_tip = self.get_landmark_point(landmarks, self.NOSE_TIP, frame.shape)
        
        # Get nose size from face proportions
        left_cheek = self.get_landmark_point(landmarks, self.LEFT_CHEEK, frame.shape)
        right_cheek = self.get_landmark_point(landmarks, self.RIGHT_CHEEK, frame.shape)
        face_width = abs(right_cheek[0] - left_cheek[0])
        
        radius = int(face_width * 0.12)
        
        overlay = frame.copy()
        cv2.circle(overlay, nose_tip, radius, (0, 0, 220), -1)
        # Highlight
        highlight = (nose_tip[0] - radius // 3, nose_tip[1] - radius // 3)
        cv2.circle(overlay, highlight, radius // 4, (100, 100, 255), -1)
        
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
    def draw_devil_horns(self, frame, landmarks):
        """Draw devil horns."""
        forehead = self.get_landmark_point(landmarks, self.FOREHEAD_CENTER, frame.shape)
        left_cheek = self.get_landmark_point(landmarks, self.LEFT_CHEEK, frame.shape)
        right_cheek = self.get_landmark_point(landmarks, self.RIGHT_CHEEK, frame.shape)
        
        face_width = abs(right_cheek[0] - left_cheek[0])
        horn_height = int(face_width * 0.5)
        horn_width = int(face_width * 0.15)
        
        overlay = frame.copy()
        
        # Left horn
        left_base = (forehead[0] - face_width // 4, forehead[1] - horn_height // 6)
        left_pts = np.array([
            [left_base[0] - horn_width, left_base[1]],
            [left_base[0] - horn_width * 2, left_base[1] - horn_height],
            [left_base[0], left_base[1]],
        ], np.int32)
        cv2.fillPoly(overlay, [left_pts], (30, 30, 180))
        
        # Right horn
        right_base = (forehead[0] + face_width // 4, forehead[1] - horn_height // 6)
        right_pts = np.array([
            [right_base[0], right_base[1]],
            [right_base[0] + horn_width * 2, right_base[1] - horn_height],
            [right_base[0] + horn_width, right_base[1]],
        ], np.int32)
        cv2.fillPoly(overlay, [right_pts], (30, 30, 180))
        
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
    def apply_blur_background(self, frame, results_seg):
        """Blur background, keep person sharp."""
        if results_seg.segmentation_mask is None:
            return frame
            
        mask = results_seg.segmentation_mask
        condition = mask > 0.5
        
        # Blur the whole frame
        blurred = cv2.GaussianBlur(frame, (55, 55), 0)
        
        # Combine: person from original, background from blurred
        output = np.where(condition[:, :, None], frame, blurred)
        return output.astype(np.uint8)
        
    def apply_cartoon(self, frame):
        """Apply cartoon effect."""
        # Reduce colors
        data = np.float32(frame).reshape((-1, 3))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
        _, labels, centers = cv2.kmeans(data, 8, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        centers = np.uint8(centers)
        result = centers[labels.flatten()].reshape(frame.shape)
        
        # Edge detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
        
        # Combine
        edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        cartoon = cv2.bitwise_and(result, edges_colored)
        
        return cartoon
        
    def draw_rainbow_paint(self, frame, landmarks):
        """Draw rainbow colors on face."""
        overlay = frame.copy()
        
        h, w = frame.shape[:2]
        
        # Get face bounding region
        xs = [landmarks.landmark[i].x * w for i in range(468)]
        ys = [landmarks.landmark[i].y * h for i in range(468)]
        
        min_x, max_x = int(min(xs)), int(max(xs))
        min_y, max_y = int(min(ys)), int(max(ys))
        
        face_h = max_y - min_y
        
        # Rainbow stripes across face
        colors = [
            (0, 0, 255),      # Red
            (0, 127, 255),    # Orange
            (0, 255, 255),    # Yellow
            (0, 255, 0),      # Green
            (255, 0, 0),      # Blue
            (130, 0, 75),     # Indigo
            (255, 0, 139),    # Violet
        ]
        
        stripe_h = face_h // len(colors)
        
        for i, color in enumerate(colors):
            y_start = min_y + i * stripe_h
            y_end = y_start + stripe_h
            cv2.rectangle(overlay, (min_x, y_start), (max_x, y_end), color, -1)
        
        # Create mask from face mesh landmarks
        face_outline_indices = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                               397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                               172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        
        points = []
        for idx in face_outline_indices:
            x = int(landmarks.landmark[idx].x * w)
            y = int(landmarks.landmark[idx].y * h)
            points.append([x, y])
        points = np.array(points, np.int32)
        
        # Create mask
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [points], 255)
        
        # Apply mask to overlay
        masked_overlay = cv2.bitwise_and(overlay, overlay, mask=mask)
        inv_mask = cv2.bitwise_not(mask)
        background = cv2.bitwise_and(frame, frame, mask=inv_mask)
        
        combined = cv2.add(background, masked_overlay)
        cv2.addWeighted(combined, 0.5, frame, 0.5, 0, frame)
        
    def apply_filter(self, frame, face_results, seg_results=None):
        """Apply the current filter to the frame."""
        if not self.filter_enabled or face_results.multi_face_landmarks is None:
            return frame
            
        landmarks = face_results.multi_face_landmarks[0]
        
        if self.current_filter == self.FILTER_SUNGLASSES:
            self.draw_sunglasses(frame, landmarks)
        elif self.current_filter == self.FILTER_MUSTACHE:
            self.draw_mustache(frame, landmarks)
        elif self.current_filter == self.FILTER_CAT_EARS:
            self.draw_cat_ears(frame, landmarks)
        elif self.current_filter == self.FILTER_CLOWN_NOSE:
            self.draw_clown_nose(frame, landmarks)
        elif self.current_filter == self.FILTER_DEVIL_HORNS:
            self.draw_devil_horns(frame, landmarks)
        elif self.current_filter == self.FILTER_BLUR_BG:
            if seg_results:
                frame = self.apply_blur_background(frame, seg_results)
        elif self.current_filter == self.FILTER_CARTOON:
            frame = self.apply_cartoon(frame)
        elif self.current_filter == self.FILTER_RAINBOW:
            self.draw_rainbow_paint(frame, landmarks)
            
        return frame
        
    def draw_mesh(self, frame, face_results):
        """Draw face mesh visualization."""
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                self.mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                
    def draw_ui(self, frame):
        """Draw UI overlay."""
        h, w = frame.shape[:2]
        
        # Filter name
        filter_name = self.FILTER_NAMES.get(self.current_filter, "Unknown")
        status = "ON" if self.filter_enabled else "OFF"
        text = f"Filter: {filter_name} [{status}]"
        
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3)
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Controls hint
        hint = "1-8: Filters | SPACE: Toggle | M: Mesh | S: Save | Q: Quit"
        cv2.putText(frame, hint, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(frame, hint, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
    def save_screenshot(self, frame):
        """Save current frame as screenshot."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"face_filter_{timestamp}.png"
        cv2.imwrite(filename, frame)
        print(f"Saved: {filename}")
        
    def handle_key(self, key):
        """Handle keyboard input."""
        if key == ord('q') or key == 27:  # Q or ESC
            self.running = False
        elif key == ord(' '):
            self.filter_enabled = not self.filter_enabled
        elif key == ord('m'):
            self.show_mesh = not self.show_mesh
        elif key == ord('f'):
            self.fullscreen = not self.fullscreen
            if self.fullscreen:
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        elif key == ord('s'):
            return 'save'
        elif ord('1') <= key <= ord('8'):
            self.current_filter = key - ord('0')
            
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
            
        print("Face Filters started!")
        print("Press 1-8 to change filters, SPACE to toggle, Q to quit")
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process face mesh
            face_results = self.face_mesh.process(rgb_frame)
            
            # Process segmentation for blur background
            seg_results = None
            if self.current_filter == self.FILTER_BLUR_BG:
                seg_results = self.selfie_seg.process(rgb_frame)
            
            # Apply filter
            frame = self.apply_filter(frame, face_results, seg_results)
            
            # Draw mesh if enabled
            if self.show_mesh:
                self.draw_mesh(frame, face_results)
                
            # Draw UI
            self.draw_ui(frame)
            
            # Show frame
            cv2.imshow(self.window_name, frame)
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            action = self.handle_key(key)
            if action == 'save':
                self.save_screenshot(frame)
                
        cap.release()
        cv2.destroyAllWindows()
        self.face_mesh.close()
        self.selfie_seg.close()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Face Filters - AR effects with MediaPipe")
    parser.add_argument("--camera", "-c", type=int, default=0,
                       help="Camera device ID (default: 0)")
    parser.add_argument("--fullscreen", "-f", action="store_true",
                       help="Start in fullscreen mode")
    parser.add_argument("--filter", type=int, default=1, choices=range(1, 9),
                       help="Starting filter (1-8, default: 1)")
    
    args = parser.parse_args()
    
    app = FaceFiltersApp(
        camera_id=args.camera,
        fullscreen=args.fullscreen
    )
    app.current_filter = args.filter
    
    try:
        app.run()
    except KeyboardInterrupt:
        print("\nGoodbye!")


if __name__ == "__main__":
    main()
