# ==========================================
# FULL AI HAND WATCH TRACKING SYSTEM
# Servo moves ONLY when watch detected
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
# DEFINE MODEL (SAME AS TRAINING)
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
port = "COM5"  # Change if needed
board = pyfirmata2.Arduino(port)

servo_pinX = board.get_pin('d:9:s')
servo_pinY = board.get_pin('d:10:s')

# Initial servo position
prev_servoX = 90
prev_servoY = 90
servo_pinX.write(prev_servoX)
servo_pinY.write(prev_servoY)

# ==========================================
# MEDIAPIPE SETUP
# ==========================================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1)

# ==========================================
# AI PARAMETERS
# ==========================================
confidence_threshold = 0.85
stable_frames_required = 5
stable_counter = 0
alpha = 0.25  # smoothing factor

# ==========================================
# CAMERA
# ==========================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

print("AI Hand Tracking System Started")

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

    tracking_active = False

    if results.multi_hand_landmarks:

        lm = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        # Extract 42 landmarks
        landmarks = np.array([[p.x, p.y] for p in lm.landmark]).flatten()
        input_tensor = torch.tensor(
            landmarks, dtype=torch.float32).unsqueeze(0).to(device)

        # Prediction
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

        # Stability logic
        if predicted_class == "watch_hand" and conf_value > confidence_threshold:
            stable_counter += 1
        else:
            stable_counter = 0

        if stable_counter >= stable_frames_required:
            tracking_active = True

    else:
        stable_counter = 0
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

        # Wrist landmark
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
                    "AI TARGET LOCKED",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

    else:
        # Servo holds last position (no movement)
        cv2.putText(frame,
                    "TRACKING STOPPED",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2)

    cv2.imshow("AI Hand Watch Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==========================================
# CLEANUP
# ==========================================
cap.release()
cv2.destroyAllWindows()
hands.close()
board.exit()
