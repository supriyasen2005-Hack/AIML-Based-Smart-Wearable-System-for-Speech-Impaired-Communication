import cv2
import torch
import torch.nn as nn
import mediapipe as mp
import numpy as np
import os
import string

# --- CONFIG ---
BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "alphabet_model.pth")

# --- 1. DETERMINE CLASSES ---
# Strategy: Scan the dataset folder again to reconstruct the class list.
# This ensures the order (0=A, 1=B, etc.) matches your training exactly.
try:
    CLASSES = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
    print(f"--- Detected {len(CLASSES)} Classes from 'dataset' folder ---")
    print(CLASSES)
except FileNotFoundError:
    print("⚠ Warning: 'dataset' folder not found.")
    print("Reverting to standard A-Z alphabet.")
    # Fallback if you deleted the dataset folder
    CLASSES = list(string.ascii_uppercase)

NUM_CLASSES = len(CLASSES)

# --- MODEL DEFINITION (Must match training) ---
class AlphabetNet(nn.Module):
    def __init__(self, num_classes):
        super(AlphabetNet, self).__init__()
        self.fc1 = nn.Linear(42, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes) 
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# --- SETUP ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Initialize model with the correct number of classes
model = AlphabetNet(NUM_CLASSES).to(device)

try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    print("✔ Model loaded successfully.")
except Exception as e:
    print(f"⚠ Error loading model: {e}")
    print("Did you run train_model.py?")
    exit()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

print("--- Starting Prediction ---")
print("Press 'Q' to quit.")

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # Preprocessing
        frame = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        prediction_text = "Waiting..."
        color = (255, 255, 255)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Extract coordinates
                lm_list = []
                for lm in hand_landmarks.landmark:
                    lm_list.extend([lm.x, lm.y])
                
                # Convert to tensor
                input_tensor = torch.tensor([lm_list], dtype=torch.float32).to(device)
                
                # Predict
                with torch.no_grad():
                    output = model(input_tensor)
                    probabilities = torch.softmax(output, 1)
                    confidence, predicted_idx = torch.max(probabilities, 1)
                    
                    idx = predicted_idx.item()
                    conf_score = confidence.item()
                
                # Safety check: Ensure index is within range
                if idx < len(CLASSES):
                    letter = CLASSES[idx]
                else:
                    letter = "Unknown"

                # Display Logic
                if conf_score > 0.7:
                    prediction_text = f"{letter} ({conf_score*100:.1f}%)"
                    color = (0, 255, 0) # Green
                else:
                    prediction_text = f"{letter} (?)"
                    color = (0, 0, 255) # Red
                
                # Draw Box Background for text
                cv2.rectangle(frame, (0,0), (300, 60), (0,0,0), -1)
                cv2.putText(frame, prediction_text, (20, 45), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow('Sign Language Translator', frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
