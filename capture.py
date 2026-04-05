import cv2
import numpy as np
import pandas as pd
import mediapipe.python.solutions as mp_solutions

# CONFIGURATION
OUTPUT_FILE = "my_gestures.csv"
CLASSES = {
    0: "Write",      # Index Finger Up
    1: "Erase",      # High Five / Open Palm
    2: "2",          # Two Fingers up
    3: "3",          # Three Fingers up
    4: "4",          # Four Fingers up
    5: "0"           # Fist
}

# Initialize MediaPipe
mp_hands = mp_solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)
mp_draw = mp_solutions.drawing_utils

data = []
cap = cv2.VideoCapture(0)

print("✅ RECORDER STARTED!")
print("Press '0' -> Record WRITE (Index Finger)")
print("Press '1' -> Record ERASE (High Five)")
print("Press '2' -> Record '2'")
print("Press '3' -> Record '3'")
print("Press '4' -> Record '4'")
print("Press '5' -> Record '0' (Fist)")
print("Press 'q' -> Quit and Save")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    # 1. Capture key press exactly ONCE per frame
    key = cv2.waitKey(1) & 0xFF
    
    # 2. Check if we should quit BEFORE anything else
    if key == ord('q'):
        break
        
    # 3. Figure out which target is pressed
    target = None
    if key == ord('0'): target = 0
    elif key == ord('1'): target = 1
    elif key == ord('2'): target = 2
    elif key == ord('3'): target = 3
    elif key == ord('4'): target = 4
    elif key == ord('5'): target = 5

    # 4. If a hand is visible and a key is pressed, record it
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            
            if target is not None:
                row = []
                for lm in hand_lms.landmark:
                    row.extend([lm.x, lm.y, lm.z])
                row.append(CLASSES[target])
                data.append(row)
                
    # Update UI text
    if len(data) > 0:
        status_text = f"Total Recorded: {len(data)} samples"
    else:
        status_text = "Press 0-5 to record, 'q' to quit"

    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Data Recorder", frame)

# --- THE FIX: Save logic is now OUTSIDE the loop ---
# This guarantees it runs when you press 'q'
cap.release()
cv2.destroyAllWindows()

if len(data) > 0:
    cols = []
    for i in range(21):
        cols.extend([f'x{i}', f'y{i}', f'z{i}'])
    cols.append('target')
    df = pd.DataFrame(data, columns=cols)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ SUCCESS: Saved {len(data)} samples to {OUTPUT_FILE}")
else:
    print("\n⚠️ WARNING: No data recorded. File not saved.")