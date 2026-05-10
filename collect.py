import os
import cv2
import string

# --- CONFIGURATION ---
DATA_DIR = "./dataset"
CLASSES = list(string.ascii_uppercase) # A-Z
IMAGES_PER_CLASS = 100

# Create main directory
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

cap = cv2.VideoCapture(0)

print("--- Alphabet Data Collection ---")
print("Press 'Q' to start recording a class.")

for letter in CLASSES:
    # Create folder for the letter (e.g., dataset/A)
    class_dir = os.path.join(DATA_DIR, letter)
    if not os.path.exists(class_dir):
        os.makedirs(class_dir)
        
    print(f"\n>>> GET READY FOR LETTER: '{letter}' <<<")
    
    # Wait loop
    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        
        # UI
        cv2.putText(frame, f"Target: {letter}", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'Q' to collect", (50, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow('Collector', frame)
        if cv2.waitKey(25) == ord('q'):
            break

    # Capture loop
    counter = 0
    while counter < IMAGES_PER_CLASS:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        
        # Save Image
        save_path = os.path.join(class_dir, f"{letter}_{counter}.jpg")
        cv2.imwrite(save_path, frame)
        
        # UI
        cv2.putText(frame, f"Collecting {letter}: {counter}/{IMAGES_PER_CLASS}", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow('Collector', frame)
        cv2.waitKey(10) # Small delay
        counter += 1

print("\n--- Collection Complete ---")
cap.release()
cv2.destroyAllWindows()
