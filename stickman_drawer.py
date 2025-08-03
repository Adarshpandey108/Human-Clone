import cv2

# Define custom color palette
RED = (0, 0, 255)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)

def draw_pose(canvas, landmarks, h, w, threshold=0.5):
    connections = [
        (11, 13), (13, 15),  # Left Arm
        (12, 14), (14, 16),  # Right Arm
        (11, 12),            # Shoulders
        (11, 23), (12, 24),  # Torso
        (23, 24), (23, 25), (25, 27),  # Left Leg
        (24, 26), (26, 28)   # Right Leg
    ]
    
    # Draw joints
    for lm in landmarks:
        if lm.visibility > threshold:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(canvas, (cx, cy), 5, RED, -1)

    # Draw limbs
    for start, end in connections:
        lm1, lm2 = landmarks[start], landmarks[end]
        if lm1.visibility > threshold and lm2.visibility > threshold:
            x1, y1 = int(lm1.x * w), int(lm1.y * h)
            x2, y2 = int(lm2.x * w), int(lm2.y * h)
            cv2.line(canvas, (x1, y1), (x2, y2), WHITE, 3)

def draw_hands(canvas, hand_results, h, w):
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(canvas, (cx, cy), 3, GREEN, -1)
