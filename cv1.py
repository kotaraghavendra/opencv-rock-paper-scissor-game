import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import time
import random
import math

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

def get_distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)

def classify_gesture(hand_landmarks):
    index_ratio = get_distance(hand_landmarks[8], hand_landmarks[5]) / max(get_distance(hand_landmarks[6], hand_landmarks[5]), 0.0001)
    middle_ratio = get_distance(hand_landmarks[12], hand_landmarks[9]) / max(get_distance(hand_landmarks[10], hand_landmarks[9]), 0.0001)
    ring_ratio = get_distance(hand_landmarks[16], hand_landmarks[13]) / max(get_distance(hand_landmarks[14], hand_landmarks[13]), 0.0001)
    pinky_ratio = get_distance(hand_landmarks[20], hand_landmarks[17]) / max(get_distance(hand_landmarks[18], hand_landmarks[17]), 0.0001)
    
    threshold = 1.35
    
    index_open = index_ratio > threshold
    middle_open = middle_ratio > threshold
    ring_open = ring_ratio > threshold
    pinky_open = pinky_ratio > threshold
    
    if index_open and middle_open and ring_open and pinky_open:
        return "Paper"
    elif index_open and middle_open and not ring_open and not pinky_open:
        return "Scissors"
    elif not index_open and not middle_open and not ring_open and not pinky_open:
        return "Rock"
    
    return "Unknown"

def draw_hand(frame, hand_landmarks):
    h, w, c = frame.shape
    
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        p1 = hand_landmarks[start_idx]
        p2 = hand_landmarks[end_idx]
        
        pt1 = (int(p1.x * w), int(p1.y * h))
        pt2 = (int(p2.x * w), int(p2.y * h))
        cv2.line(frame, pt1, pt2, (255, 230, 0), 2, cv2.LINE_AA)
        
    for lm in hand_landmarks:
        pt = (int(lm.x * w), int(lm.y * h))
        cv2.circle(frame, pt, 5, (128, 0, 255), -1, cv2.LINE_AA)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "hand_landmarker.task")

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

print(f"Loading Hand Landmarker from {model_path}...")
landmarker = HandLandmarker.create_from_options(options)
print("Landmarker loaded successfully!")

cap = cv2.VideoCapture(0)

player_score = 0
computer_score = 0

state = "START"
state_start_time = 0
countdown_duration = 3.0
result_duration = 3.5
playing_timeout = 5.0

computer_choice = None
player_choice = None
round_result = None
result_message = ""

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame from camera.")
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )
    result = landmarker.detect(mp_image)

    current_gesture = "None"
    hand_detected = len(result.hand_landmarks) > 0

    if hand_detected:
        hand_landmarks = result.hand_landmarks[0]
        draw_hand(frame, hand_landmarks)
        current_gesture = classify_gesture(hand_landmarks)

    now = time.time()
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 85), (15, 15, 15), -1)
    cv2.rectangle(overlay, (0, height - 85), (width, height), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(frame, f"YOU: {player_score}", (30, 55), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 191, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"CPU: {computer_score}", (width - 200, 55), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 71, 255), 2, cv2.LINE_AA)

    if hand_detected:
        gesture_color = (0, 255, 0) if current_gesture != "Unknown" else (0, 165, 255)
        cv2.putText(frame, f"Gesture: {current_gesture}", (30, height - 35), cv2.FONT_HERSHEY_DUPLEX, 0.9, gesture_color, 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "No Hand Detected", (30, height - 35), cv2.FONT_HERSHEY_DUPLEX, 0.9, (120, 120, 120), 2, cv2.LINE_AA)

    if state == "START":
        cv2.putText(frame, "PRESS SPACE TO PLAY ROUND", (width // 2 - 260, height // 2), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Prepare to show Rock, Paper, or Scissors", (width // 2 - 275, height // 2 + 50), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1, cv2.LINE_AA)

    elif state == "COUNTDOWN":
        elapsed = now - state_start_time
        remaining = countdown_duration - elapsed

        if remaining <= 0:
            state = "PLAYING"
            state_start_time = now
        else:
            countdown_num = int(math.ceil(remaining))
            pulse = 3.0 + (remaining - int(remaining)) * 1.5
            color = (0, 255, 0) if countdown_num == 3 else ((0, 255, 255) if countdown_num == 2 else (0, 0, 255))
            
            cv2.putText(frame, str(countdown_num), (width // 2 - 40, height // 2 + 50), cv2.FONT_HERSHEY_DUPLEX, pulse, color, 5, cv2.LINE_AA)
            cv2.putText(frame, "READY...", (width // 2 - 80, height // 2 - 80), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)

    elif state == "PLAYING":
        elapsed = now - state_start_time
        
        if current_gesture in ["Rock", "Paper", "Scissors"]:
            player_choice = current_gesture
            computer_choice = random.choice(["Rock", "Paper", "Scissors"])
            
            if player_choice == computer_choice:
                round_result = "TIE"
                result_message = "IT'S A TIE!"
            elif (player_choice == "Rock" and computer_choice == "Scissors") or \
                 (player_choice == "Paper" and computer_choice == "Rock") or \
                 (player_choice == "Scissors" and computer_choice == "Paper"):
                round_result = "PLAYER"
                result_message = "YOU WIN!"
                player_score += 1
            else:
                round_result = "COMPUTER"
                result_message = "COMPUTER WINS!"
                computer_score += 1
                
            state = "RESULT"
            state_start_time = now
            
        elif elapsed > playing_timeout:
            player_choice = "None"
            computer_choice = random.choice(["Rock", "Paper", "Scissors"])
            round_result = "COMPUTER"
            result_message = "TIMEOUT! CPU WINS!"
            computer_score += 1
            state = "RESULT"
            state_start_time = now
        else:
            cv2.putText(frame, "SHOW YOUR GESTURE NOW!", (width // 2 - 240, height // 2 - 30), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)
            time_left = int(math.ceil(playing_timeout - elapsed))
            cv2.putText(frame, f"Time remaining: {time_left}s", (width // 2 - 140, height // 2 + 30), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

    elif state == "RESULT":
        elapsed = now - state_start_time
        if elapsed > result_duration:
            state = "START"
        else:
            res_color = (0, 255, 0) if round_result == "PLAYER" else ((0, 0, 255) if round_result == "COMPUTER" else (0, 255, 255))
            cv2.putText(frame, result_message, (width // 2 - 180, height // 2 - 80), cv2.FONT_HERSHEY_DUPLEX, 1.6, res_color, 4, cv2.LINE_AA)
            
            cv2.putText(frame, f"YOU: {player_choice.upper()}", (width // 2 - 240, height // 2 + 20), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 191, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, "VS", (width // 2 - 20, height // 2 + 20), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"CPU: {computer_choice.upper()}", (width // 2 + 60, height // 2 + 20), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 71, 255), 2, cv2.LINE_AA)
            
            reset_in = int(math.ceil(result_duration - elapsed))
            cv2.putText(frame, f"Next round in {reset_in}s...", (width // 2 - 90, height - 35), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.imshow("Rock Paper Scissors", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' ') and state == "START":
        state = "COUNTDOWN"
        state_start_time = now

cap.release()
cv2.destroyAllWindows()
landmarker.close()
print("Game terminated cleanly.")