import cv2
import time
import os
import requests
from datetime import datetime, time as dtime
from ultralytics import YOLO
from collections import deque

# ================= CONFIG =================

CAMERA_ID = 0
MODEL_PATH = "best.pt"

TELEGRAM_BOT_TOKEN = "8423352351:AAEiYCZ7G77qNIkMfWzw0QUrKe_-YukXxd8"
TELEGRAM_CHAT_ID = "8320424625"

ALERT_START = dtime(0, 0)     # allow all day for testing
ALERT_END   = dtime(23, 59)

PRESENCE_REQUIRED = 2.0      # seconds (LOW for testing)
MISS_TOLERANCE = 1.5         # seconds
COOLDOWN = 20

CONF_THRES = 0.35            # LOWER confidence (important!)

VIDEO_DURATION = 5           # seconds to record after detection
VIDEO_FPS = 20.0             # FPS for recorded video
BUFFER_SIZE = 60             # frames to keep in buffer (3 seconds at 20fps)

LABELS = {0: "MASK", 1: "NO MASK", 2: "PARTIAL MASK"}

# ========================================

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("Model loaded")

cap = cv2.VideoCapture(CAMERA_ID)
if not cap.isOpened():
    print("Camera not accessible")
    exit()

# Get camera properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

presence_start = None
last_seen = None
current_label = None
last_alert_time = 0

# Video recording variables
frame_buffer = deque(maxlen=BUFFER_SIZE)
is_recording = False
video_writer = None
recording_start = None
frames_recorded = 0

print("✅ System started")

def time_allowed():
    now = datetime.now().time()
    return ALERT_START <= now <= ALERT_END

def send_message(text):
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            data={"chat_id": TELEGRAM_CHAT_ID, "text": text},
            timeout=5
        )
        print(f"✅ Message sent: {text}")
    except Exception as e:
        print(f"❌ Failed to send message: {e}")

def send_photo(image_path):
    try:
        with open(image_path, 'rb') as photo:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                data={"chat_id": TELEGRAM_CHAT_ID},
                files={"photo": photo},
                timeout=10
            )
        print(f"✅ Photo sent: {image_path}")
        os.remove(image_path)
    except Exception as e:
        print(f"❌ Failed to send photo: {e}")

def send_video(video_path):
    try:
        with open(video_path, 'rb') as video:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendVideo",
                data={"chat_id": TELEGRAM_CHAT_ID},
                files={"video": video},
                timeout=30
            )
        print(f"✅ Video sent: {video_path}")
        os.remove(video_path)
    except Exception as e:
        print(f"❌ Failed to send video: {e}")

def save_snapshot(frame, label):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"alert_snapshot_{label.replace(' ', '_')}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
    print(f"📸 Snapshot saved: {filename}")
    return filename

def start_video_recording(frame):
    global video_writer, is_recording, recording_start, frames_recorded

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"alert_video_{timestamp}.mp4"

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(filename, fourcc, VIDEO_FPS, (frame_width, frame_height))

    # Write buffered frames first
    for buffered_frame in frame_buffer:
        video_writer.write(buffered_frame)
        frames_recorded += 1

    is_recording = True
    recording_start = time.time()
    print(f"🎥 Started recording: {filename}")
    return filename

def stop_video_recording(video_filename):
    global video_writer, is_recording, frames_recorded

    if video_writer:
        video_writer.release()
        video_writer = None
        is_recording = False
        print(f"🎥 Stopped recording: {video_filename} ({frames_recorded} frames)")
        frames_recorded = 0
        return video_filename
    return None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Always buffer frames for pre-recording
    frame_buffer.append(frame.copy())

    detected = False
    label = None

    results = model(frame, conf=CONF_THRES, verbose=False)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = LABELS.get(cls)
            detected = True

            # Draw bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            color = (0, 255, 0) if label == "MASK" else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            break

    now = time.time()

    # ===== STABLE PRESENCE TRACKING =====
    if detected:
        if presence_start is None:
            presence_start = now
        last_seen = now
        current_label = label
    else:
        if last_seen and (now - last_seen) < MISS_TOLERANCE:
            pass
        else:
            presence_start = None
            last_seen = None
            current_label = None

    presence = 0.0
    if presence_start:
        presence = now - presence_start

    TimeOK = time_allowed()

    # Display info on frame
    info_text = f"Label: {current_label or 'None'} | Presence: {presence:.1f}s"
    cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    print(
        f"Detected={detected} | Label={current_label} | "
        f"Presence={presence:.1f}s | TimeOK={TimeOK} | Recording={is_recording}"
    )

    # ===== ALERT =====
    if (
        current_label
        and presence >= PRESENCE_REQUIRED
        and TimeOK
        and (now - last_alert_time) > COOLDOWN
        and not is_recording
    ):
        last_alert_time = now

        # Send alert message
        send_message(f"🚨 ALERT: {current_label} detected for {presence:.1f}s")
        print("🚨 ALERT TRIGGERED")

        # Save and send snapshot
        snapshot_path = save_snapshot(frame, current_label)
        send_photo(snapshot_path)

        # Start video recording
        video_filename = start_video_recording(frame)

    # ===== VIDEO RECORDING =====
    if is_recording:
        video_writer.write(frame)
        frames_recorded += 1

        # Check if recording duration is complete
        if (now - recording_start) >= VIDEO_DURATION:
            video_path = stop_video_recording(video_filename)
            if video_path:
                send_video(video_path)

    cv2.imshow("Live Feed", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
if is_recording:
    stop_video_recording(video_filename)

cap.release()
cv2.destroyAllWindows()
print("✅ System stopped")
