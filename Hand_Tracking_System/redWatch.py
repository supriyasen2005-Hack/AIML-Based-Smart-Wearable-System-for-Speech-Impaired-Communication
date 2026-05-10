# ================================
# RED WATCH HAND TRACKING SYSTEM
# Using MediaPipe + Trained Model
# ================================

import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
import pyfirmata2

# ----------------------------
# LOAD CLASSES
# ----------------------------
classes = np.load("classes.npy", allow_pickle=True)
NUM_CLASSES = len(classes)

# ----------------------------
# DEFINE MODEL (MUST MATCH TRAINING)
# ----------------------------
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

# ----------------------------
# LOAD MODEL
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AlphabetNet(NUM_CLASSES)
model.load_state_dict(torch.load("hand_model.pth", map_location=device))
model.to(device)
model.eval()

print("Model Loaded Successfully!")
print("Classes:", classes)

# ----------------------------
# ARDUINO SETUP
# ----------------------------
port = "COM5"   # change if needed
board = pyfirmata2.Arduino(port)

servo_pinX = board.get_pin('d:9:s')
servo_pinY = board.get_pin('d:10:s')

# Initial position
servo_pinX.write(90)
servo_pinY.write(90)

# ----------------------------
# MEDIAPIPE SETUP
# ----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

# ----------------------------
# CAMERA SETUP
# ----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

print("System Ready...")

# ----------------------------
# MAIN LOOP
# ----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:

        lm = results.multi_hand_landmarks[0]

        # Draw landmarks
        mp.solutions.drawing_utils.draw_landmarks(
            frame, lm, mp_hands.HAND_CONNECTIONS)

        # Extract 42 landmark values
        landmarks = np.array([[p.x, p.y] for p in lm.landmark]).flatten()

        input_tensor = torch.tensor(
            landmarks, dtype=torch.float32).unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            output = model(input_tensor)
            _, predicted = torch.max(output, 1)

        predicted_class = classes[predicted.item()]

        cv2.putText(frame, f"{predicted_class}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        # ----------------------------
        # SERVO TRACKING IF WATCH DETECTED
        # ----------------------------
        if predicted_class == "watch_hand":

            # Use wrist landmark (index 0)
            cx = int(lm.landmark[0].x * w)
            cy = int(lm.landmark[0].y * h)

            # Draw tracking point
            cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)

            # Map to servo angles
            servoX = np.interp(cx, [0, w], [180, 0])
            servoY = np.interp(cy, [0, h], [180, 0])

            servoX = np.clip(servoX, 0, 180)
            servoY = np.clip(servoY, 0, 180)

            servo_pinX.write(servoX)
            servo_pinY.write(servoY)

            cv2.putText(frame, "TARGET LOCKED",
                        (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2)

    else:
        cv2.putText(frame, "NO HAND",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

    cv2.imshow("Red Watch Tracking System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ----------------------------
# CLEANUP
# ----------------------------
cap.release()
cv2.destroyAllWindows()
hands.close()
board.exit()
