import cv2
import mediapipe as mp

class PoseDetector:
    def __init__(self):
        self.pose = mp.solutions.pose.Pose(static_image_mode=False, min_detection_confidence=0.5, model_complexity=1)
        self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2)
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands

    def find_pose(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_results = self.pose.process(rgb)
        hand_results = self.hands.process(rgb)
        return pose_results, hand_results
