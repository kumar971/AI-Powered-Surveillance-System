"""
alert_system.py — Automatic alert for abnormal behaviour detection.

When Running/Fighting/Falling is detected:
  1. Captures screenshot of the annotated frame
  2. Logs to SQLite database
  3. Sends email with screenshot attached

Cooldown: one alert per person per behaviour every 30 seconds
(prevents email spam when someone is running for 10 seconds straight).
"""

import os
import time
import sqlite3
import smtplib
import threading
import cv2
import numpy as np
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage

try:
    import pytz
    IST = pytz.timezone("Asia/Kolkata")
except ImportError:
    IST = None


# ─── Configuration ────────────────────────────────────────────────────

ABNORMAL_BEHAVIOURS = ["Running", "Fighting", "Falling"]

# Email settings — UPDATE THESE with your credentials
SENDER_EMAIL = "preetambailwad77@gmail.com"
APP_PASSWORD  = "utkb ygvk rubd wuzs"   # Google App Password (no spaces)

# Cooldown: seconds between alerts for the SAME person + SAME behaviour
ALERT_COOLDOWN = 30

# Folders
SCREENSHOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
DB_PATH        = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alerts.db")


# ─── Database ─────────────────────────────────────────────────────────

def _init_db():
    """Create alerts table if it doesn't exist."""
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id TEXT DEFAULT 'Cam1',
            message TEXT,
            timestamp TEXT,
            image_path TEXT
        )
    """)
    # Migrate old databases that don't have camera_id column
    try:
        cursor.execute("ALTER TABLE alerts ADD COLUMN camera_id TEXT DEFAULT 'Cam1'")
        conn.commit()
    except Exception:
        pass  # column already exists
    conn.commit()
    return conn


def save_to_db(conn, message, timestamp, image_path, camera_id="Cam1"):
    """Insert alert record into database. Returns the DB-assigned row ID."""
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO alerts (camera_id, message, timestamp, image_path) VALUES (?, ?, ?, ?)",
            (camera_id, message, timestamp, image_path)
        )
        conn.commit()
        db_id = cursor.lastrowid   # ← actual DB id (matches dashboard search)
        print(f"[Alert] DB saved #{db_id} [{camera_id}]: {message}")
        return db_id
    except Exception as e:
        print(f"[Alert] DB error: {e}")
        return None


# ─── Screenshot ───────────────────────────────────────────────────────

def capture_screenshot(frame, track_id, behaviour):
    """
    Save the annotated frame as a screenshot.
    Uses the actual video frame (cv2 image) instead of pyautogui
    so it works on servers and captures the correct frame.
    """
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"alert_ID{track_id}_{behaviour}_{timestamp_str}.png"
    filepath = os.path.join(SCREENSHOT_DIR, filename)

    try:
        cv2.imwrite(filepath, frame)
        print(f"[Alert] Screenshot saved: {filename}")
        return filepath
    except Exception as e:
        print(f"[Alert] Screenshot error: {e}")
        return None


# ─── Email ────────────────────────────────────────────────────────────

def send_email_alert(receiver_email, track_id, behaviour, timestamp, screenshot_path, camera_id="Cam1", alert_id=None):
    """Send email alert with screenshot attached. Runs in a separate thread."""
    if not receiver_email or receiver_email.strip() == "":
        print("[Alert] No receiver email configured, skipping email")
        return

    alert_id_str = f"#{alert_id}" if alert_id is not None else ""

    try:
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = receiver_email
        msg["Subject"] = f"⚠️ AI Surveillance Alert {alert_id_str} [{camera_id}] — {behaviour} Detected"

        body = f"""
🚨 ABNORMAL BEHAVIOUR DETECTED 🚨

Alert ID  : {alert_id_str}
Camera    : {camera_id}
Person ID : {track_id}
Behaviour : {behaviour}
Date/Time : {timestamp}

This is an automated alert from the AI-Powered Security & Surveillance System.
Immediate attention may be required.

---
AI Surveillance System
"""
        msg.attach(MIMEText(body, "plain"))

        # Attach screenshot
        if screenshot_path and os.path.exists(screenshot_path):
            with open(screenshot_path, "rb") as f:
                img = MIMEImage(f.read())
                img.add_header(
                    "Content-Disposition", "attachment",
                    filename=os.path.basename(screenshot_path)
                )
                msg.attach(img)

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.send_message(msg)
        server.quit()

        print(f"[Alert] Email sent to {receiver_email}: [{camera_id}] ID {track_id} {behaviour}")

    except Exception as e:
        print(f"[Alert] Email error: {e}")


def send_email_async(receiver_email, track_id, behaviour, timestamp, screenshot_path, camera_id="Cam1", alert_id=None):
    """Non-blocking email send (doesn't slow down video processing)."""
    t = threading.Thread(
        target=send_email_alert,
        args=(receiver_email, track_id, behaviour, timestamp, screenshot_path, camera_id, alert_id),
        daemon=True,
    )
    t.start()


# ─── Alert Manager ────────────────────────────────────────────────────

class AlertManager:
    """
    Manages automatic alerts for abnormal behaviour detection.

    Usage (inside pipeline processing loop):
        alert_mgr = AlertManager(receiver_email="someone@gmail.com")

        for each frame:
            for each person:
                if person.label in ABNORMAL:
                    alert_mgr.check_and_alert(frame, track_id, label)
    """

    def __init__(self, receiver_email="", enabled=True, camera_id="Cam1"):
        self.receiver_email = receiver_email
        self.enabled = enabled
        self.camera_id = camera_id
        self.cooldowns = {}  # (track_id, behaviour) → last_alert_time
        self.db_conn = _init_db()
        self.alert_count = 0

        print(f"[Alert] AlertManager initialised (email={receiver_email or 'not set'}, camera={camera_id})")

    def _get_timestamp(self):
        """Get current Indian Standard Time."""
        if IST:
            return datetime.now(IST).strftime("%d-%m-%Y %I:%M:%S %p")
        else:
            return datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")

    def _is_on_cooldown(self, track_id, behaviour):
        """Check if this person+behaviour combo was alerted recently."""
        key = (track_id, behaviour)
        last_time = self.cooldowns.get(key, 0)
        return (time.time() - last_time) < ALERT_COOLDOWN

    def _set_cooldown(self, track_id, behaviour):
        """Mark this person+behaviour as just alerted."""
        self.cooldowns[(track_id, behaviour)] = time.time()

    def _cleanup_cooldowns(self):
        """Remove expired cooldown entries."""
        now = time.time()
        expired = [k for k, v in self.cooldowns.items()
                   if (now - v) > ALERT_COOLDOWN * 2]
        for k in expired:
            del self.cooldowns[k]

    def check_and_alert(self, frame, track_id, behaviour, confidence=0.0):
        """
        Check if behaviour is abnormal and trigger alert if not on cooldown.

        Parameters
        ----------
        frame      : BGR annotated frame (numpy array)
        track_id   : person's display ID
        behaviour  : detected behaviour string
        confidence : detection confidence
        """
        if not self.enabled:
            return

        if behaviour not in ABNORMAL_BEHAVIOURS:
            return

        if confidence < 0.60:
            return  # don't alert on low confidence

        if self._is_on_cooldown(track_id, behaviour):
            return

        # ── TRIGGER ALERT ─────────────────────────────────────────────
        self._set_cooldown(track_id, behaviour)
        self.alert_count += 1

        timestamp = self._get_timestamp()
        message = f"Person ID: {track_id} detected {behaviour.upper()} behavior"

        # 1. Screenshot
        screenshot_path = capture_screenshot(frame, track_id, behaviour)

        # 2. Save to database — returns the actual DB row ID
        db_id = save_to_db(self.db_conn, message, timestamp, screenshot_path, self.camera_id)

        # 3. Send email with the real DB id so security can look it up in dashboard
        send_email_async(
            self.receiver_email, track_id, behaviour,
            timestamp, screenshot_path, self.camera_id,
            alert_id=db_id,
        )

        print(f"[Alert] #{self.alert_count}: {message} at {timestamp}")

        # Periodic cleanup
        if self.alert_count % 10 == 0:
            self._cleanup_cooldowns()

    def get_recent_alerts(self, limit=20):
        """Fetch recent alerts from database."""
        try:
            cursor = self.db_conn.cursor()
            cursor.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
            )
            return cursor.fetchall()
        except Exception:
            return []

    def get_alert_count(self):
        """Total alerts in database."""
        try:
            cursor = self.db_conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM alerts")
            return cursor.fetchone()[0]
        except Exception:
            return 0

    def log_zone_intrusion(self, frame, track_id, label):
        """ADDED: Log zone intrusion — same DB, same email, same screenshots."""
        if not self.enabled:
            return
        self.alert_count += 1
        timestamp = self._get_timestamp()
        message = f"Person ID: {track_id} ({label}) entered RESTRICTED ZONE"
        screenshot_path = capture_screenshot(frame, track_id, "ZONE_INTRUSION")
        db_id = save_to_db(self.db_conn, message, timestamp, screenshot_path, self.camera_id)
        send_email_async(
            self.receiver_email, track_id, "ZONE INTRUSION",
            timestamp, screenshot_path, self.camera_id,
            alert_id=db_id,
        )

    def log_zone_intrusion_multi(self, frame, new_intruders, all_zone_persons):
        """
        Log zone intrusion alert.
        new_intruders  : persons whose cooldown just fired (triggered this alert)
        all_zone_persons: ALL persons currently inside the zone (shown in email/DB)
        """
        if not self.enabled:
            return
        self.alert_count += 1
        timestamp = self._get_timestamp()

        # DB message: list every person currently in zone with their behaviour
        all_str = ", ".join(
            f"ID {p['track_id']} ({p['label']})" for p in all_zone_persons
        )
        new_str = ", ".join(
            f"ID {p['track_id']}" for p in new_intruders
        )
        message = (
            f"{len(all_zone_persons)} person(s) in RESTRICTED ZONE | "
            f"New: {new_str} | All: {all_str}"
        )

        # Screenshot captures full frame — all intruders visible
        first_id = new_intruders[0]["track_id"]
        screenshot_path = capture_screenshot(frame, first_id, "ZONE_INTRUSION")
        db_id = save_to_db(self.db_conn, message, timestamp, screenshot_path, self.camera_id)

        # Email body lists everyone currently in the zone, with real DB id
        send_email_async(
            self.receiver_email, all_str, "ZONE INTRUSION",
            timestamp, screenshot_path, self.camera_id,
            alert_id=db_id,
        )
        print(f"[Zone] #{self.alert_count}: {message}")
