# utils.py

import cv2
import pytesseract
from fpdf import FPDF
import geocoder
import os
from datetime import datetime
from ultralytics import YOLO
from twilio.rest import Client
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import numpy as np
import google.generativeai as genai
from PIL import Image

# --- Configuration ---
try:
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
except Exception as e:
    print(f"Gemini API key not configured: {e}")
try:
    # --- THIS IS THE CHANGE ---
    # Switch back to downloading the model from the internet
    plate_model = YOLO('keremberke/yolov8m-license-plate')
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    plate_model = None


# --- Vehicle Screenshot Module ---
def crop_other_vehicle_image(frame, save_path):
    """Finds the largest vehicle, crops it, and saves it to the given path."""
    try:
        vehicle_model = YOLO('yolov8n.pt')
        results = vehicle_model(frame)
    except Exception as e:
        print(f"Error loading or using vehicle model: {e}")
        return None

    largest_area = 0
    best_box = None
    vehicle_classes = [2, 3, 5, 7] # car, motorcycle, bus, truck

    for r in results:
        for box in r.boxes:
            if box.cls[0] in vehicle_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2 - x1) * (y2 - y1)
                if area > largest_area:
                    largest_area = area
                    best_box = (x1, y1, x2, y2)

    if best_box:
        x1, y1, x2, y2 = best_box
        vehicle_crop = frame[y1:y2, x1:x2]
        cv2.imwrite(save_path, vehicle_crop)
        print(f"Screenshot of other vehicle saved to {save_path}")
        return save_path
    
    print("No other vehicle found for screenshot.")
    return None

# --- AI Summary Module ---
def generate_accident_summary(video_path, num_frames=8):
    if not os.getenv("GOOGLE_API_KEY"):
        return "AI summary not available due to missing API key."
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0: return "Could not read video for summary."
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    extracted_frames = []
    for i in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            extracted_frames.append(Image.fromarray(frame_rgb))
    cap.release()
    if not extracted_frames: return "Could not extract frames for summary."
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        prompt_parts = [
            "You are an expert accident investigator. Analyze these frames from a dashcam video leading up to a collision. The frames are in chronological order. ",
            "Provide a brief, one-paragraph summary of the event. Describe the vehicles involved by color and type if possible, and the nature of the collision (e.g., 'rear-ended', 't-boned at an intersection'). ",
            "Be concise and objective. Do not speculate on fault.",
            *extracted_frames
        ]
        print("Generating AI summary... (this may take a moment)")
        response = model.generate_content(prompt_parts)
        return response.text.strip()
    except Exception as e:
        print(f"Error generating AI summary: {e}")
        return f"AI summary generation failed: {e}"

# --- Crash Detection Module ---
def detect_crash_by_spike(mean_magnitude, motion_history, spike_factor, min_threshold):
    if not motion_history: return False
    avg_motion = sum(motion_history) / len(motion_history)
    if mean_magnitude > avg_motion * spike_factor and mean_magnitude > min_threshold:
        return True
    return False

# --- License Plate Recognition Module ---
def extract_license_plate(frame, save_path):
    """Detects license plate and saves the processed image to the given path."""
    if not plate_model: return None, "N/A"
    results = plate_model(frame)
    for r in results:
        for box in r.boxes:
            if box.conf[0] > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                plate_crop = frame[y1:y2, x1:x2]
                plate_crop = cv2.resize(plate_crop, (0, 0), fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                gray_plate = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                filtered_plate = cv2.bilateralFilter(gray_plate, 11, 17, 17)
                thresh_plate = cv2.threshold(filtered_plate, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
                custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
                try:
                    plate_text = pytesseract.image_to_string(thresh_plate, config=custom_config).strip()
                    if plate_text:
                        cv2.imwrite(save_path, thresh_plate)
                        print(f"Detected License Plate Text: {plate_text}")
                        return save_path, plate_text
                except Exception as e:
                    return None, "OCR Error"
    return None, "Not Found"

# --- Location Simulation Module ---
def get_simulated_location():
    g = geocoder.ip('me')
    if g.ok:
        return f"{g.city}, {g.state}, {g.country} (Lat: {g.latlng[0]:.4f}, Lon: {g.latlng[1]:.4f})"
    return "Location not found"

# --- PDF Report Generation Module ---
def generate_report(timestamp, location, video_path, plate_image_path, plate_text, summary, other_vehicle_image_path, report_path):
    """Generates a PDF accident report at the given path."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Vehicle Accident Report", ln=True, align='C')
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Accident Summary", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.multi_cell(0, 5, summary)
    pdf.ln(5)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Details", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(0, 8, f"Timestamp: {datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.cell(0, 8, f"Simulated Location: {location}", ln=True)
    pdf.cell(0, 8, f"Pre-Crash Footage: {os.path.basename(video_path)}", ln=True)
    pdf.ln(5)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Other Vehicle Information", ln=True)
    pdf.set_font("Arial", '', 11)
    if other_vehicle_image_path and os.path.exists(other_vehicle_image_path):
        pdf.image(other_vehicle_image_path, w=100)
        pdf.ln(5)
    pdf.cell(0, 8, f"Detected License Plate Text: {plate_text}", ln=True)
    if plate_image_path and os.path.exists(plate_image_path):
        pdf.image(plate_image_path, w=100)
    else:
        pdf.cell(0, 8, "License plate image not available.", ln=True)
    pdf.output(report_path)
    print(f"Generated report: {report_path}")
    return report_path

# --- Emergency Alerts Modules ---
def send_email_alert(report_path, location):
    email_address = os.getenv("EMAIL_ADDRESS")
    email_password = os.getenv("EMAIL_PASSWORD")
    if not email_address or not email_password: return
    msg = MIMEMultipart()
    msg['From'] = email_address
    msg['To'] = email_address
    msg['Subject'] = f"EMERGENCY: Accident Detected near {location.split('(')[0]}"
    body = f"An accident has been detected.\nLocation: {location}\n\nPlease find the detailed report attached."
    msg.attach(MIMEText(body, 'plain'))
    with open(report_path, "rb") as attachment:
        part = MIMEBase('application', 'octet-stream')
        part.set_payload(attachment.read())
    encoders.encode_base64(part)
    part.add_header("Content-Disposition", f"attachment; filename= {os.path.basename(report_path)}")
    msg.attach(part)
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(email_address, email_password)
        server.sendmail(email_address, email_address, msg.as_string())
        server.quit()
        print("Email alert sent successfully.")
    except Exception as e:
        print(f"Failed to send email: {e}")

def send_sms_alert(location):
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    twilio_phone = os.getenv("TWILIO_PHONE_NUMBER")
    emergency_contact = os.getenv("EMERGENCY_CONTACT_PHONE")
    if not all([account_sid, auth_token, twilio_phone, emergency_contact]):
        return
    try:
        client = Client(account_sid, auth_token)
        message_body = f"Emergency! A potential vehicle accident has been detected near: {location.split('(')[0].strip()}"
        message = client.messages.create(body=message_body, from_=twilio_phone, to=emergency_contact)
        print("SMS alert sent successfully.")
    except Exception as e:
        print(f"Failed to send SMS:\n{e}")