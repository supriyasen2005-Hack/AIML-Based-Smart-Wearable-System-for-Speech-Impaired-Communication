import os
import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

# --- CONFIG ---
BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "dataset")

# --- 1. DYNAMIC CLASS DETECTION ---
# instead of hardcoding, we scan the directory
if not os.path.exists(DATA_DIR):
    print(f"Error: Dataset folder not found at: {DATA_DIR}")
    print("Please make sure your 'dataset' folder is in the same directory.")
    exit()

# Get all folder names in the dataset directory (these become your classes)
CLASSES = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
NUM_CLASSES = len(CLASSES)


print(f"--- Detected {NUM_CLASSES} Classes ---")
print(CLASSES)

if NUM_CLASSES == 0:
    print("Error: No class folders found in 'dataset'.")
    exit()

MODEL_FILENAME = "supriyo_model.pth"
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)

EPOCHS = 50
BATCH_SIZE = 32

# Mapping Class Name -> Number (A->0, B->1, Hello->2...)
label_map = {label: idx for idx, label in enumerate(CLASSES)}

# --- HELPER: Extract Landmarks ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

def get_landmarks(image):
    """Returns a flat list of 42 (21x2) coordinates."""
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    if results.multi_hand_landmarks:
        lm = results.multi_hand_landmarks[0]
        # Flatten x, y coordinates for all 21 landmarks
        return np.array([[p.x, p.y] for p in lm.landmark]).flatten() 
    return None

# --- 2. LOAD & PROCESS IMAGES ---
data = []
labels = []

print("\n--- Step 1: Processing Images into Landmarks ---")

for class_name in CLASSES:
    folder_path = os.path.join(DATA_DIR, class_name)
    
    print(f"Processing '{class_name}'...")
    
    # Iterate through images in the folder
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        
        # specific check to ensure we only try to read images
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        image = cv2.imread(img_path)
        if image is None: continue
        
        lm_data = get_landmarks(image)
        if lm_data is not None:
            data.append(lm_data)
            labels.append(label_map[class_name])

if len(data) == 0:
    print("No landmarks found! Make sure your images show a clear hand.")
    exit()

X = np.array(data, dtype=np.float32)
y = np.array(labels, dtype=np.int64)
print(f"Data Prepared: {X.shape[0]} samples.")

# --- 3. PREPARE DATASET ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
test_dataset = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 4. DEFINE MODEL ---
class AlphabetNet(nn.Module):
    def __init__(self, num_classes):
        super(AlphabetNet, self).__init__()
        self.fc1 = nn.Linear(42, 128) # 21 landmarks * 2 (x,y)
        self.fc2 = nn.Linear(128, 64)
        # Dynamic output size based on folders found
        self.fc3 = nn.Linear(64, num_classes) 
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Initialize model with the number of classes we found
model = AlphabetNet(NUM_CLASSES)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- 5. TRAIN ---
print("\n--- Step 2: Training Model ---")
for epoch in range(EPOCHS):
    model.train()
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
    if (epoch+1) % 10 == 0:
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in test_loader:
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        print(f"Epoch {epoch+1}/{EPOCHS} | Accuracy: {100 * correct / total:.2f}%")

# --- 6. SAVE ---
# Saves to the same directory as the script
torch.save(model.state_dict(), MODEL_PATH)
print(f"Model saved successfully to: {MODEL_PATH}")

# Save the class names so the predictor knows what 0, 1, 2 mean
# We save this as a simple text file or .npy
np.save(os.path.join(BASE_DIR, "classes.npy"), CLASSES)
print("Class labels saved to classes.npy")

hands.close()
