import cv2
import os
import pandas as pd
import mediapipe.python.solutions as mp_solutions

# --- CONFIGURATION ---
# Change this to the path where you extracted your downloaded dataset
DATASET_FOLDER = "path/to/your/dataset_folder" 
OUTPUT_FILE = "my_gestures.csv"

# Your exact project classes
CLASSES = {
    "0": "Write",      # Folder '0'
    "1": "Erase",      # Folder '1'
    "2": "2",          # Folder '2'
    "3": "3",          # Folder '3'
    "4": "4",          # Folder '4'
    "5": "0"           # Folder '5' (Fist)
}

# Initialize MediaPipe (Set to static_image_mode=True for processing saved images)
mp_hands = mp_solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True, 
    max_num_hands=1,
    min_detection_confidence=0.5
)

data = []
print("🔄 Starting Dataset Conversion...")

# Loop through each folder (0, 1, 2, 3, 4, 5)
for folder_name, label_name in CLASSES.items():
    folder_path = os.path.join(DATASET_FOLDER, folder_name)
    
    if not os.path.exists(folder_path):
        print(f"⚠️ Skipping folder '{folder_name}' (Not found)")
        continue
        
    print(f"📂 Processing images for gesture: {label_name}...")
    
    # Loop through every image in the folder
    for filename in os.listdir(folder_path):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            img_path = os.path.join(folder_path, filename)
            image = cv2.imread(img_path)
            
            if image is None:
                continue

            # Convert BGR to RGB for MediaPipe
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_image)
            
            # If MediaPipe successfully finds a hand in the image, extract nodes!
            if results.multi_hand_landmarks:
                for hand_lms in results.multi_hand_landmarks:
                    row = []
                    for lm in hand_lms.landmark:
                        row.extend([lm.x, lm.y, lm.z]) # Get x, y, z
                    row.append(label_name) # Add the target label
                    data.append(row)

# Save to CSV in the exact format train_gnn.py expects
if len(data) > 0:
    cols = []
    for i in range(21):
        cols.extend([f'x{i}', f'y{i}', f'z{i}'])
    cols.append('target')
    
    df = pd.DataFrame(data, columns=cols)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ SUCCESS: Converted {len(data)} images into {OUTPUT_FILE}!")
    print("🎯 You can now run 'python train_gnn.py' to train your model.")
else:
    print("\n❌ Failed: No hands were detected in any of the images.")

hands.close()