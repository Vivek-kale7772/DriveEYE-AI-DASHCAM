# main.py

import cv2
import time
from datetime import datetime
from collections import deque
import os
from dotenv import load_dotenv
import numpy as np
from pathlib import Path

# Explicitly load the .env file
dotenv_path = Path(__file__).resolve().parent / '.env'
load_dotenv(dotenv_path=dotenv_path)

from utils import (
    extract_license_plate, 
    get_simulated_location, 
    generate_report, 
    send_email_alert, 
    send_sms_alert,
    detect_crash_by_spike,
    generate_accident_summary,
    crop_other_vehicle_image
)

# --- CONFIGURATION ---
BUFFER_SECONDS = 30
RESIZE_WIDTH = 640
PROCESS_EVERY_N_FRAMES = 5
HISTORY_SIZE = 20
SPIKE_FACTOR = 5.0
MIN_MOTION_THRESHOLD = 1.0

def main():
    # Use either the live video stream or a local file
    # video_source = "http://10.183.140.108:8080/video"
    video_source = os.path.join("data", "dashcam_video.mp4")
    
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source at {video_source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30
        
    buffer_size = int(BUFFER_SECONDS * fps)
    
    frame_buffer = deque(maxlen=buffer_size)
    motion_history = deque(maxlen=HISTORY_SIZE)

    crash_detected = False
    prev_resized_gray = None
    frame_count = 0

    print("Starting dashcam monitor... Press 'q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame_count += 1
        frame_buffer.append(frame)
        
        aspect_ratio = frame.shape[0] / frame.shape[1]
        resized_frame = cv2.resize(frame, (RESIZE_WIDTH, int(RESIZE_WIDTH * aspect_ratio)))

        if frame_count % PROCESS_EVERY_N_FRAMES == 0:
            current_resized_gray = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2GRAY)

            mean_magnitude = 0
            if prev_resized_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_resized_gray, current_resized_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                mean_magnitude = np.mean(magnitude)
            
            if not crash_detected and len(motion_history) == HISTORY_SIZE:
                if detect_crash_by_spike(mean_magnitude, motion_history, SPIKE_FACTOR, MIN_MOTION_THRESHOLD):
                    print("\n!!! CRASH DETECTED !!!")
                    crash_detected = True 
                    crash_time = int(time.time())
                    timestamp_str = datetime.fromtimestamp(crash_time).strftime('%Y-%m-%d_%H-%M-%S')
                    crash_frame = frame_buffer[-1]

                    # 1. Create a unique folder for this incident
                    incident_dir = os.path.join("reports", timestamp_str)
                    os.makedirs(incident_dir, exist_ok=True)
                    print(f"Created incident folder: {incident_dir}")

                    # 2. Define all file paths for this incident
                    output_video_path = os.path.join(incident_dir, "pre_crash_footage.mp4")
                    other_vehicle_image_save_path = os.path.join(incident_dir, "other_vehicle.jpg")
                    plate_image_save_path = os.path.join(incident_dir, "license_plate.jpg")
                    report_save_path = os.path.join(incident_dir, "accident_report.pdf")

                    # --- Post-Crash Procedure ---
                    print("3. Saving pre-crash footage...")
                    height, width, _ = frame_buffer[0].shape
                    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
                    for f in list(frame_buffer):
                        out.write(f)
                    out.release()
                    print(f"   -> Footage saved to {output_video_path}")

                    print("4. Generating AI Summary...")
                    summary = generate_accident_summary(output_video_path)
                    print(f"   -> AI Summary: {summary}")
                    
                    print("5. Getting screenshot of other vehicle...")
                    vehicle_image_path = crop_other_vehicle_image(crash_frame, other_vehicle_image_save_path)

                    print("6. Extracting license plate...")
                    plate_image_path, plate_text = extract_license_plate(crash_frame, plate_image_save_path)

                    print("7. Getting simulated location...")
                    location = get_simulated_location()
                    print(f"   -> Location: {location}")

                    print("8. Generating PDF report...")
                    final_report_path = generate_report(crash_time, location, output_video_path, plate_image_path, plate_text, summary, vehicle_image_path, report_save_path)

                    print("9. Sending emergency alerts...")
                    send_sms_alert(location)
                    send_email_alert(final_report_path, location)

                    print("\n--- Accident Response Procedure Complete ---")
                    break 

            motion_history.append(mean_magnitude)
            prev_resized_gray = current_resized_gray

        cv2.imshow('Dashcam Feed', resized_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Application closed.")

if __name__ == "__main__":
    main()