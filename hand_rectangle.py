import cv2
import numpy as np
import mediapipe as mp
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque

# Path to your hand_landmarker model
model_path = "hand_landmarker.task"

# Setup MediaPipe HandLandmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

hand_landmarker = HandLandmarker.create_from_options(options)

# Fingertips: Thumb + Index + Middle + Ring + Pinky
fingertips = [4, 8, 12, 16, 20]

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Set high resolution for full screen effect
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# Optional: make the OpenCV window fullscreen
cv2.namedWindow("Magical Two-Hand Orb", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Magical Two-Hand Orb", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


# Start time for timestamp calculation
start_time = time.time()

# Trail effect
trail = deque(maxlen=40)

# Smooth circle center
smooth_center = None
smooth_factor = 0.2  # smaller = smoother

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int((time.time() - start_time) * 1000)

    result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

    hand_centers = []

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            x_list, y_list = [], []
            for idx in fingertips:
                lm = hand[idx]
                x_list.append(int(lm.x * w))
                y_list.append(int(lm.y * h))
            hx = int(np.mean(x_list))
            hy = int(np.mean(y_list))
            hand_centers.append((hx, hy))

            # Draw fingertips
            for x, y in zip(x_list, y_list):
                cv2.circle(frame, (x, y), 6, (0, 255, 0), cv2.FILLED)

    if len(hand_centers) == 2:
        x1, y1 = hand_centers[0]
        x2, y2 = hand_centers[1]

        # Compute center
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        # Smooth center movement
        if smooth_center is None:
            smooth_center = [cx, cy]
        else:
            smooth_center[0] += int((cx - smooth_center[0]) * smooth_factor)
            smooth_center[1] += int((cy - smooth_center[1]) * smooth_factor)
        cx, cy = smooth_center

        # Radius based on distance
        radius = int(np.sqrt((x2 - x1)**2 + (y2 - y1)**2) // 2)

        # Dynamic color (rainbow-ish)
        color = (
            int(127 + 128 * np.sin(radius * 0.05)),
            int(127 + 128 * np.sin(radius * 0.1)),
            int(127 + 128 * np.sin(radius * 0.15))
        )

        # Glow effect
        for i in range(6):
            overlay = frame.copy()
            glow_radius = radius + i * 5
            alpha = max(0.05, 0.3 - i*0.04)
            cv2.circle(overlay, (cx, cy), glow_radius, color, 2)
            frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        # Draw main orb
        cv2.circle(frame, (cx, cy), radius, color, 3)

        # Trail effect
        trail.append((cx, cy))
        for i, (tx, ty) in enumerate(trail):
            alpha = (i + 1) / len(trail)
            cv2.circle(frame, (tx, ty), 7, (0, 255, 255), -1)

    cv2.imshow("Magical Two-Hand Orb", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
