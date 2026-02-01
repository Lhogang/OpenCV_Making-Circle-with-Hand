from mediapipe.python.solutions import hands

# Initialize Hands module
mp_hands = hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

print("MediaPipe Hands module loaded successfully:", mp_hands)
