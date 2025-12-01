#!/usr/bin/env python3
import sys
import time
import cv2
import numpy as np
import serial
import argparse
from collections import Counter
import os

# Suppress TensorFlow clutter
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
from tensorflow.keras.models import load_model

# ---------------------- CONFIGURATION ----------------------
DEFAULT_MODEL_PATH = "waste_model.h5"
DEFAULT_SERIAL_PORT = '/dev/tty.usbmodem141011' 
BAUDRATE = 9600
CAM_INDEX = 0
FRAME_W, FRAME_H = 640, 480
BOX_SIZE = 224

# --- SENSITIVITY TUNING ---
# 1. Detection: How much contrast is needed to trigger "Object Found"?
#    Increase this if it triggers on empty background.
STD_THRESHOLD = 25.0    

# 2. Accuracy: How sure must the model be? (0.0 to 1.0)
#    If set to 0.80, it ignores predictions between 0.20 and 0.80.
CONFIDENCE_THRESHOLD = 0.80 

CLASSIFY_DURATION = 1.0  # Seconds to gather votes
PRE_FLIP_WAIT = 2.0      # Seconds to show result before flipping
COOLDOWN = 1.0           # Safety delay after action
# -----------------------------------------------------------

# --- STATES ---
STATE_SEARCHING = "SEARCHING"
STATE_CLASSIFYING = "CLASSIFYING"
STATE_WAITING = "WAITING"
STATE_ACTING = "ACTING"
STATE_WAIT_FOR_CLEAR = "WAIT_FOR_CLEAR"

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=str, default=DEFAULT_SERIAL_PORT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH)
    return parser.parse_args()

def safe_open_serial(port, baud):
    try:
        s = serial.Serial(port, baud, timeout=1)
        time.sleep(2.0) 
        print(f"SUCCESS: Connected to Arduino on {port}")
        return s
    except Exception as e:
        print(f"WARNING: Arduino not connected ({e}). Simulation mode.")
        return None

def send_command(ser, label):
    if ser:
        try:
            cmd = b'G' if label == "green" else b'B'
            ser.write(cmd)
            print(f"[SERIAL] Sent: {cmd}")
        except Exception as e:
            print(f"ERROR: Serial write failed: {e}")
    else:
        print(f"[SIMULATION] Hardware Action -> {label}")

def preprocess_roi(roi):
    """
    Prepare the image for the AI. 
    IMPORTANT: If your model is totally wrong, swap the method below.
    """
    # Resize to what your model expects (usually 128x128 or 224x224)
    img = cv2.resize(roi, (128, 128)) 
    img = img.astype(np.float32)
    
    # --- METHOD 1: Standard (0 to 1) ---
    # Use this if you trained with Rescaling(1./255)
    img = img / 255.0
    
    # --- METHOD 2: MobileNet/ResNet Style (-1 to 1) ---
    # Use this if Method 1 is inaccurate. Uncomment the line below:
    # img = (img / 127.5) - 1.0
    
    img = np.expand_dims(img, axis=0)
    return img

def main():
    args = get_args()
    
    print(f"Loading Model: {args.model}...")
    try:
        model = load_model(args.model)
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load model: {e}")
        sys.exit(1)
        
    arduino = safe_open_serial(args.port, BAUDRATE)
    
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    current_state = STATE_SEARCHING
    state_start_time = 0.0
    predictions = []
    final_decision = None

    print("System Ready. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret: continue

            # --- GEOMETRY ---
            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2
            half = BOX_SIZE // 2
            x1, y1 = max(0, cx - half), max(0, cy - half)
            x2, y2 = min(w, cx + half), min(h, cy + half)
            roi = frame[y1:y2, x1:x2]
            
            # Metric for "Is there an object?"
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            std_dev = np.std(gray)

            # --- STATE MACHINE ---
            
            # 1. SEARCHING
            if current_state == STATE_SEARCHING:
                color = (0, 255, 0) # Green box
                
                # Debug Text
                cv2.putText(frame, f"Empty? (Curr: {std_dev:.1f} vs Thresh: {STD_THRESHOLD})", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                if std_dev > STD_THRESHOLD:
                    current_state = STATE_CLASSIFYING
                    predictions = [] 
                    state_start_time = time.time()

            # 2. CLASSIFYING (With Confidence Check)
            elif current_state == STATE_CLASSIFYING:
                color = (0, 255, 255) # Yellow box
                
                # If object moved away, reset
                if std_dev < (STD_THRESHOLD - 5.0):
                    current_state = STATE_SEARCHING
                    continue

                # Run Inference
                input_tensor = preprocess_roi(roi)
                pred_raw = model(input_tensor, training=False)
                
                # Get raw probability (0.0 to 1.0)
                # Assuming output [0] is probability of Green/Positive class
                raw_score = float(pred_raw[0][0]) if pred_raw.shape[-1] == 1 else float(pred_raw[0][1])

                # CONFIDENCE LOGIC
                label = "uncertain"
                if raw_score > CONFIDENCE_THRESHOLD:
                    label = "green"
                elif raw_score < (1.0 - CONFIDENCE_THRESHOLD):
                    label = "blue"
                
                if label != "uncertain":
                    predictions.append(label)

                # VISUALIZE CONFIDENCE
                # Bar moves right for Green, stays left for Blue
                bar_len = int(raw_score * 200)
                cv2.rectangle(frame, (10, 60), (10 + 200, 80), (50,50,50), -1) # Gray background
                if raw_score > 0.5:
                    cv2.rectangle(frame, (10, 60), (10 + bar_len, 80), (0,255,0), -1) # Green bar
                else:
                    cv2.rectangle(frame, (10 + bar_len, 60), (210, 80), (255,0,0), -1) # Blue bar
                
                cv2.putText(frame, f"Score: {raw_score:.2f} ({label})", (220, 75), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

                # Time check
                elapsed = time.time() - state_start_time
                if elapsed > CLASSIFY_DURATION:
                    if len(predictions) > 0:
                        final_decision = Counter(predictions).most_common(1)[0][0]
                        print(f"DECISION: {final_decision} (Votes: {len(predictions)})")
                        current_state = STATE_WAITING
                        state_start_time = time.time()
                    else:
                        print("Uncertain. Retrying...")
                        state_start_time = time.time() # Extend time

            # 3. WAITING
            elif current_state == STATE_WAITING:
                color = (0, 0, 255) # Red box
                elapsed = time.time() - state_start_time
                remaining = PRE_FLIP_WAIT - elapsed
                
                cv2.putText(frame, f"Result: {final_decision.upper()}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(frame, f"Action in {remaining:.1f}s", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                if elapsed > PRE_FLIP_WAIT:
                    current_state = STATE_ACTING

            # 4. ACTING
            elif current_state == STATE_ACTING:
                send_command(arduino, final_decision)
                current_state = STATE_WAIT_FOR_CLEAR
                state_start_time = time.time() 

            # 5. WAIT FOR CLEAR
            elif current_state == STATE_WAIT_FOR_CLEAR:
                color = (255, 0, 255) # Purple box
                cv2.putText(frame, "Please Remove Object...", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                
                # Check if background is clear again
                if std_dev < (STD_THRESHOLD - 5.0):
                    print("Area clear. Resetting system.")
                    # Short cooldown to ensure hands are away
                    time.sleep(0.5) 
                    current_state = STATE_SEARCHING

            # Draw Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.imshow("Smart Sorter", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        if arduino: arduino.close()
        cap.release()
        cv2.destroyAllWindows()
        print("System Shutdown.")

if __name__ == "__main__":
    main()