# ==========================================
# HYBRID AI + RED COLOR WATCH TRACKING
# Strict Professional Version
# ==========================================

import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
import pyfirmata2

# ==========================================
# LOAD CLASSES
# ==========================================
classes = np.load("classes.npy", allow_pickle=True)
NUM_CLASSES = len(classes)

# ==========================================
# DEFINE MODEL
# ==========================================
class AlphabetNet(nn.Module):
    def __init__(self, num_classes):
        super(AlphabetNet, self).__init__()
        self.fc1 = nn.Linear(42, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ==========================================
# LOAD MODEL
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AlphabetNet(NUM_CLASSES)
model.load_state_dict(torch.load("hand_model.pth", map_location=device))
model.to(device)
model.eval()

print("Model Loaded Successfully")
print("Classes:", classes)

# ==========================================
# ARDUINO SETUP
# ==========================================
port = "COM5"
board = pyfirmata2.Arduino(port)

servo_pinX = board.get_pin('d:9:s')
servo_pinY = board.get_pin('d:10:s')

prev_servoX = 90
prev_servoY = 90

servo_pinX.write(prev_servoX)
servo_pinY.write(prev_servoY)

# ==========================================
# RED COLOR DETECTION FUNCTION
# ==========================================
def detect_red_color(frame, cx, cy):
    size = 60
    x1 = max(cx - size, 0)
    y1 = max(cy - size, 0)
    x2 = min(cx + size, frame.shape[1])
    y2 = min(cy + size, frame.shape[0])

    roi = frame[y1:y2, x1:x2]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = mask1 + mask2
    red_pixels = cv2.countNonZero(red_mask)

    return red_pixels > 500

# ==========================================
# MEDIAPIPE SETUP
# ==========================================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1)

# ==========================================
# AI CONTROL PARAMETERS
# ==========================================
confidence_threshold = 0.88
stable_frames_required = 5
lost_frames_limit = 3

stable_counter = 0
lost_counter = 0
tracking_active = False

alpha = 0.25

# ==========================================
# CAMERA
# ==========================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

print("HYBRID AI System Started")

# ==========================================
# MAIN LOOP
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:

        lm = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        landmarks = np.array([[p.x, p.y] for p in lm.landmark]).flatten()
        input_tensor = torch.tensor(
            landmarks, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        predicted_class = classes[predicted.item()]
        conf_value = confidence.item()

        cv2.putText(frame,
                    f"{predicted_class} ({conf_value:.2f})",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        # ======================================
        # HYBRID VALIDATION LOGIC
        # ======================================
        if predicted_class == "watch_hand" and conf_value > confidence_threshold:

            cx = int(lm.landmark[0].x * w)
            cy = int(lm.landmark[0].y * h)

            red_detected = detect_red_color(frame, cx, cy)

            if red_detected:
                stable_counter += 1
                lost_counter = 0
            else:
                stable_counter = 0
                lost_counter += 1

        else:
            stable_counter = 0
            lost_counter += 1

        if stable_counter >= stable_frames_required:
            tracking_active = True

        if lost_counter >= lost_frames_limit:
            tracking_active = False

    else:
        stable_counter = 0
        lost_counter += 1
        if lost_counter >= lost_frames_limit:
            tracking_active = False

        cv2.putText(frame,
                    "NO HAND",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

    # ======================================
    # SERVO CONTROL
    # ======================================
    if tracking_active:

        cx = int(lm.landmark[0].x * w)
        cy = int(lm.landmark[0].y * h)

        cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)

        target_servoX = np.interp(cx, [0, w], [180, 0])
        target_servoY = np.interp(cy, [0, h], [180, 0])

        servoX = prev_servoX + alpha * (target_servoX - prev_servoX)
        servoY = prev_servoY + alpha * (target_servoY - prev_servoY)

        servoX = np.clip(servoX, 0, 180)
        servoY = np.clip(servoY, 0, 180)

        servo_pinX.write(servoX)
        servo_pinY.write(servoY)

        prev_servoX = servoX
        prev_servoY = servoY

        cv2.putText(frame,
                    "TARGET LOCKED",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

    else:
        cv2.putText(frame,
                    "TRACKING STOPPED",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2)

    cv2.imshow("Hybrid AI Watch Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==========================================
# CLEANUP
# ==========================================
cap.release()
cv2.destroyAllWindows()
hands.close()
board.exit()
