import cv2
import torch
import numpy as np
import joblib
import mediapipe.python.solutions as mp_solutions
from train_gnn import HandGNN, CONNECTIONS
from collections import deque, Counter  # --- NEW: Added for smoothing ---

# ==========================================
# CONFIGURATION & INITIALIZATION
# ==========================================
mp_hands = mp_solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,  # <--- EDITED: Changed from 1 to 2
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)
mp_draw = mp_solutions.drawing_utils

try:
    le = joblib.load('label_encoder.pkl')
    model = HandGNN(len(le.classes_))
    model.load_state_dict(torch.load('hand_gnn_model.pth'))
    model.eval()
    edge_index = torch.tensor(CONNECTIONS, dtype=torch.long).t().contiguous()
    print("✅ AI Model Loaded Successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

canvas = None
prev_point = None

# UI Colors
COLORS = {
    "BLUE": (255, 0, 0), "GREEN": (0, 255, 0), "RED": (0, 0, 255),
    "BLACK": (0, 0, 0), "WHITE": (255, 255, 255),
    "GRAY": (150, 150, 150), "DARK_GRAY": (50, 50, 50)
}

# Application State
current_color = COLORS["GREEN"]
current_tool = "PEN"       
app_mode = "AI"            
mode_cooldown = 0          

BRUSH_THICKNESS = 8

# --- NEW: Smoothing Buffer ---
# This remembers the AI's guesses for the last 7 frames.
gesture_buffer = deque(maxlen=7)

print("🎨 Advanced Air Canvas Initialized. Press 'q' to exit.")

# ==========================================
# MAIN APPLICATION LOOP
# ==========================================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: continue
    
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    if canvas is None: canvas = np.zeros((h, w, 3), dtype=np.uint8)

    if mode_cooldown > 0:
        mode_cooldown -= 1

    # --- 1. Draw Menu Bar ---
    cv2.rectangle(frame, (0, 0), (150, 80), COLORS["GRAY"], -1)
    cv2.putText(frame, "CLEAR", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["BLACK"], 2)
    
    cv2.rectangle(frame, (150, 0), (300, 80), COLORS["BLUE"], -1)
    cv2.putText(frame, "BLUE", (190, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["WHITE"], 2)
    
    cv2.rectangle(frame, (300, 0), (450, 80), COLORS["GREEN"], -1)
    cv2.putText(frame, "GREEN", (330, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["WHITE"], 2)
    
    cv2.rectangle(frame, (450, 0), (600, 80), COLORS["RED"], -1)
    cv2.putText(frame, "RED", (490, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["WHITE"], 2)

    cv2.rectangle(frame, (600, 0), (750, 80), (200, 200, 200), -1)
    cv2.putText(frame, "PEN", (640, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["BLACK"], 2)
    
    cv2.rectangle(frame, (750, 0), (900, 80), COLORS["DARK_GRAY"], -1)
    cv2.putText(frame, "ERASE", (780, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["WHITE"], 2)

    mode_bg_color = (0, 150, 255) if app_mode == "AI" else (255, 100, 0)
    cv2.rectangle(frame, (900, 0), (1280, 80), mode_bg_color, -1)
    cv2.putText(frame, f"MODE: {app_mode}", (980, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS["WHITE"], 3)

    # --- 2. Process Hand Data ---
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    active_gesture = "None"

    if results.multi_hand_landmarks:
        # --- EDITED: Neutral Two-Hand Logic ---
        if len(results.multi_hand_landmarks) == 2:
            active_gesture = "Neutral"
            prev_point = None
            # Draw both hands just to show they are tracked, but do nothing else
            for hand_lms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
        
        else:
            for hand_lms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                
                data_np = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms.landmark], dtype=np.float32)
                x_tensor = torch.tensor(data_np, dtype=torch.float32)
                
                with torch.no_grad():
                    logits = model(x_tensor, edge_index, torch.zeros(21, dtype=torch.long))
                    pred = logits.argmax(dim=1)
                    raw_gesture = le.inverse_transform([pred.item()])[0]

                # Apply temporal smoothing
                gesture_buffer.append(raw_gesture)
                active_gesture = Counter(gesture_buffer).most_common(1)[0][0]

                ix, iy = int(hand_lms.landmark[8].x * w), int(hand_lms.landmark[8].y * h)

                # --- 3. Interaction Logic ---
                if iy < 80:
                    if 900 < ix < 1280 and mode_cooldown == 0:
                        app_mode = "MANUAL" if app_mode == "AI" else "AI"
                        mode_cooldown = 30
                        
                    if app_mode == "MANUAL":
                        if 0 < ix < 150: canvas = np.zeros((h, w, 3), dtype=np.uint8)
                        elif 150 < ix < 300: current_color = COLORS["BLUE"]
                        elif 300 < ix < 450: current_color = COLORS["GREEN"]
                        elif 450 < ix < 600: current_color = COLORS["RED"]
                        elif 600 < ix < 750: current_tool = "PEN"
                        elif 750 < ix < 900: current_tool = "ERASER"
                    
                    prev_point = None

                else:
                    if app_mode == "AI":
                        if active_gesture == "0":
                            canvas = np.zeros((h, w, 3), dtype=np.uint8)
                            prev_point = None
                        elif active_gesture == "2":
                            current_color = COLORS["GREEN"]
                            prev_point = None
                        elif active_gesture == "3":
                            current_color = COLORS["BLUE"]
                            prev_point = None
                        elif active_gesture == "4":
                            current_color = COLORS["RED"]
                            prev_point = None
                        elif active_gesture == "Write":
                            cv2.circle(frame, (ix, iy), BRUSH_THICKNESS, current_color, -1)
                            if prev_point is not None:
                                cv2.line(canvas, prev_point, (ix, iy), current_color, BRUSH_THICKNESS)
                            prev_point = (ix, iy)
                        elif active_gesture == "Erase":
                            tx, ty = int(hand_lms.landmark[4].x * w), int(hand_lms.landmark[4].y * h)
                            px, py = int(hand_lms.landmark[20].x * w), int(hand_lms.landmark[20].y * h)
                            cx, cy = (tx + px) // 2, (ty + py) // 2
                            radius = int(np.hypot(tx - px, ty - py) / 2)
                            
                            if radius > 2:
                                cv2.circle(frame, (cx, cy), radius, COLORS["WHITE"], 2)
                                cv2.circle(canvas, (cx, cy), radius, COLORS["BLACK"], -1)
                                if prev_point is not None:
                                    cv2.line(canvas, prev_point, (cx, cy), COLORS["BLACK"], radius * 2)
                                prev_point = (cx, cy)
                            else:
                                prev_point = None
                        else:
                            prev_point = None
                            
                    elif app_mode == "MANUAL":
                        if current_tool == "PEN":
                            if active_gesture == "Write": 
                                cv2.circle(frame, (ix, iy), BRUSH_THICKNESS, current_color, -1)
                                if prev_point is not None:
                                    cv2.line(canvas, prev_point, (ix, iy), current_color, BRUSH_THICKNESS)
                                prev_point = (ix, iy)
                            else:
                                prev_point = None
                                
                        elif current_tool == "ERASER":
                            tx, ty = int(hand_lms.landmark[4].x * w), int(hand_lms.landmark[4].y * h)
                            px, py = int(hand_lms.landmark[20].x * w), int(hand_lms.landmark[20].y * h)
                            cx, cy = (tx + px) // 2, (ty + py) // 2
                            radius = int(np.hypot(tx - px, ty - py) / 2)
                            
                            if radius > 2:
                                cv2.circle(frame, (cx, cy), radius, COLORS["WHITE"], 2)
                                cv2.circle(canvas, (cx, cy), radius, COLORS["BLACK"], -1)
                                if prev_point is not None:
                                    cv2.line(canvas, prev_point, (cx, cy), COLORS["BLACK"], radius * 2)
                                prev_point = (cx, cy)
                            else:
                                prev_point = None

    # --- 4. Merge Canvas and Frame ---
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
    inv_mask = cv2.bitwise_not(mask)
    
    frame_bg = cv2.bitwise_and(frame, frame, mask=inv_mask)
    canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    combined_output = cv2.add(frame_bg, canvas_fg)

    # --- 5. Professional UI Overlay ---
    cv2.rectangle(combined_output, (0, h - 60), (700, h), COLORS["BLACK"], -1)
    
    color_name = [k for k, v in COLORS.items() if v == current_color][0]
    active_tool_display = current_tool if app_mode == "MANUAL" else ("ERASER" if active_gesture == "Erase" else "PEN")
    status_text = f"Mode: {app_mode} | Pose: {active_gesture} | Tool: {active_tool_display} ({color_name})"
    cv2.putText(combined_output, status_text, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["WHITE"], 2)

    cv2.imshow("Air Canvas - AI Powered", combined_output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()