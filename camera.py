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

LABELS = {0: "MASK", 1: "NO MASK", 2: "PARTIAL MASK"}

# Video recording settings
VIDEO_DURATION = 5.0  # seconds
FPS = 30
FRAME_BUFFER_SIZE = int(VIDEO_DURATION * FPS)

# ========================================

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("Model loaded")

cap = cv2.VideoCapture(CAMERA_ID)
if not cap.isOpened():
    print("Camera not accessible")
    exit()

presence_start = None
last_seen = None
current_label = None
last_alert_time = 0

# Frame buffer for video recording
frame_buffer = deque(maxlen=FRAME_BUFFER_SIZE)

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
    except:
        pass

def send_photo(file_path, caption):
    try:
        with open(file_path, 'rb') as photo:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                files={"photo": photo},
                timeout=10
            )
    except Exception as e:
        print(f"Failed to send photo: {e}")

def send_video(file_path, caption):
    try:
        with open(file_path, 'rb') as video:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendVideo",
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                files={"video": video},
                timeout=30
            )
    except Exception as e:
        print(f"Failed to send video: {e}")

def startapplication():
    global presence_start, last_seen, current_label, last_alert_time

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Add frame to buffer
        frame_buffer.append(frame.copy())

        detected = False
        label = None

        results = model(frame, conf=CONF_THRES, verbose=False)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = LABELS.get(cls)
                detected = True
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

        print(
            f"Detected={detected} | Label={current_label} | "
            f"Presence={presence:.1f}s | TimeOK={TimeOK}"
        )

        # ===== ALERT =====
        if (
            current_label
            and presence >= PRESENCE_REQUIRED
            and TimeOK
            and (now - last_alert_time) > COOLDOWN
        ):
            last_alert_time = now

            # Save snapshot
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            snapshot_path = f"snapshot_{timestamp}.jpg"
            cv2.imwrite(snapshot_path, frame)

            # Save video clip
            video_path = f"clip_{timestamp}.avi"
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(video_path, fourcc, FPS, (width, height))

            for buffered_frame in frame_buffer:
                out.write(buffered_frame)
            out.release()

            # Send alert with media
            alert_text = f"🚨 ALERT: {current_label} detected for {presence:.1f}s"
            send_message(alert_text)
            send_photo(snapshot_path, f"Snapshot: {current_label}")
            send_video(video_path, f"Video clip: {current_label}")

            # Clean up files
            os.remove(snapshot_path)
            os.remove(video_path)

            print("🚨 ALERT SENT WITH MEDIA")

        cv2.imshow("Live Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    startapplication()