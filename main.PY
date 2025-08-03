import cv2
import numpy as np
from pose_detector import PoseDetector
from stickman_drawer import draw_pose, draw_hands

cap = cv2.VideoCapture(0)
detector = PoseDetector()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    blank_canvas = np.zeros_like(frame)

    pose_results, hand_results = detector.find_pose(frame)

    if pose_results.pose_landmarks:
        draw_pose(blank_canvas, pose_results.pose_landmarks.landmark, h, w)

    draw_hands(blank_canvas, hand_results, h, w)

    cv2.imshow("Stickman Mirror", blank_canvas)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
