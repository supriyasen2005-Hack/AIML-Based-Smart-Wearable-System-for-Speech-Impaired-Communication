import os
import cv2
import torch
import torch.nn as nn
import mediapipe as mp
import numpy as np
import base64
import string
from flask import Flask, render_template, request, jsonify
from collections import deque, Counter

# --- 1. SETUP ---
app = Flask(__name__, template_folder='.')

# Render/Heroku provide the PORT environment variable
PORT = int(os.environ.get("PORT", 5000))

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "alphabet_model.pth")
DATA_DIR = os.path.join(BASE_DIR, "dataset")

# Force CPU for Cloud Deployment (Saves RAM/Errors on free tiers)
device = torch.device('cpu')

# --- 2. CLASSES & MODEL ---

# Auto-detect classes or default to A-Z
try:
    if os.path.exists(DATA_DIR):
        CLASSES = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
    else:
        CLASSES = list(string.ascii_uppercase)
except Exception:
    CLASSES = list(string.ascii_uppercase)
NUM_CLASSES = len(CLASSES)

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

class FrameStabilizer:
    def __init__(self, history_size=5, threshold=0.6):
        self.history = deque(maxlen=history_size)
        self.threshold = threshold

    def add_prediction(self, letter, confidence):
        if confidence > self.threshold:
            self.history.append(letter)
        else:
            self.history.append(None)

    def get_stable_prediction(self):
        valid = [x for x in self.history if x is not None]
        if not valid: return "?", 0.0
        counter = Counter(valid)
        most_common, count = counter.most_common(1)[0]
        stability = count / len(self.history)
        if stability >= 0.4: return most_common, stability
        return "?", 0.0

# Initialize
stabilizer = FrameStabilizer()
model = AlphabetNet(NUM_CLASSES).to(device)

# Load Model Safely
if os.path.exists(MODEL_PATH):
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print("✔ Model Loaded on CPU")
    except Exception as e:
        print(f"⚠ Model Load Failed: {e}")
else:
    print("⚠ No model found. Predictions will be random.")

# MediaPipe (Static Mode for API)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

# --- 3. ROUTES ---

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/process_frame", methods=["POST"])
def process_frame():
    try:
        data = request.json
        image_data = data.get("image")
        
        if not image_data:
            return jsonify({"letter": "?", "confidence": 0})
            
        # Decode Image
        header, encoded = image_data.split(",", 1)
        nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Process
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        raw_letter = "?"
        raw_conf = 0.0

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                lm_list = []
                for lm in hand_landmarks.landmark:
                    lm_list.extend([lm.x, lm.y])
                
                input_tensor = torch.tensor([lm_list], dtype=torch.float32).to(device)
                
                with torch.no_grad():
                    output = model(input_tensor)
                    probs = torch.softmax(output, 1)
                    conf, pred_idx = torch.max(probs, 1)
                    
                    idx = pred_idx.item()
                    raw_conf = conf.item()
                    
                    if idx < len(CLASSES):
                        raw_letter = CLASSES[idx]

        # Stabilize
        stabilizer.add_prediction(raw_letter, raw_conf)
        final_letter, final_conf = stabilizer.get_stable_prediction()
        
        return jsonify({"letter": final_letter, "confidence": final_conf})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"letter": "Error", "confidence": 0})

if __name__ == "__main__":
    # Local testing
    app.run(host="0.0.0.0", port=PORT, debug=True)