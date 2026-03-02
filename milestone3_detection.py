"""
SafetyEye - Milestone 3: Real-Time Detection & Alert System
============================================================
Runs the trained YOLOv8 model on a webcam or video file,
detects PPE violations, and fires alerts via console / email / log file.

Requirements:
    pip install ultralytics opencv-python-headless plyer

Usage:
    python milestone3_detection.py                        # webcam (default)
    python milestone3_detection.py --source video.mp4    # video file
    python milestone3_detection.py --source 0            # webcam index
    python milestone3_detection.py --no-display          # headless mode
    python milestone3_detection.py --email you@mail.com  # email alerts
"""

import os
import cv2
import json
import time
import queue
import smtplib
import logging
import argparse
import threading
import numpy as np
from pathlib import Path
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from collections import deque, defaultdict

# ─── Configuration ────────────────────────────────────────────────────────────

MODEL_PATH   = Path("models/safetyeye_best.pt")
META_PATH    = Path("models/model_meta.json")
LOG_DIR      = Path("logs")
SNAPSHOTS_DIR= Path("snapshots")

# Detection thresholds
CONF_THRESHOLD   = 0.45    # Minimum confidence to show detection
NMS_IOU          = 0.45    # Non-max suppression IOU
INFERENCE_IMGSZ  = 416     # Match training image size

# Alert cooldown — prevent spam (seconds)
ALERT_COOLDOWN   = 30

# Classes that trigger violations
VIOLATION_CLASSES = {
    2: "NO-Hardhat",
    3: "NO-Mask",
    4: "NO-Safety Vest",
}

# All class names
CLASS_NAMES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask",
    "NO-Safety Vest", "Person", "Safety Cone",
    "Safety Vest", "machinery", "vehicle"
]

# Colours per class (BGR)
CLASS_COLORS = {
    0:  (0, 200, 0),      # Hardhat       → green
    1:  (0, 200, 0),      # Mask          → green
    2:  (0, 0, 255),      # NO-Hardhat    → red
    3:  (0, 0, 255),      # NO-Mask       → red
    4:  (0, 0, 255),      # NO-Safety Vest→ red
    5:  (255, 200, 0),    # Person        → yellow
    6:  (255, 140, 0),    # Safety Cone   → orange
    7:  (0, 200, 0),      # Safety Vest   → green
    8:  (180, 0, 180),    # machinery     → purple
    9:  (180, 0, 180),    # vehicle       → purple
}

# ─── Logging Setup ────────────────────────────────────────────────────────────

LOG_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / f"violations_{datetime.now().strftime('%Y%m%d')}.log")
    ]
)
log = logging.getLogger("SafetyEye")


# ─── Violation Log (shared with dashboard) ────────────────────────────────────

VIOLATION_LOG_PATH = Path("logs/violation_log.json")

def append_violation_log(entry: dict):
    """Append a violation entry to the JSON log (dashboard reads this)."""
    log_data = []
    if VIOLATION_LOG_PATH.exists():
        try:
            with open(VIOLATION_LOG_PATH) as f:
                log_data = json.load(f)
        except Exception:
            log_data = []
    log_data.append(entry)
    # Keep last 500 entries
    log_data = log_data[-500:]
    with open(VIOLATION_LOG_PATH, 'w') as f:
        json.dump(log_data, f, indent=2)


# ─── Alert System ─────────────────────────────────────────────────────────────

class AlertEngine:
    """Manages cooldown and dispatches alerts through multiple channels."""

    def __init__(self, email_to=None, smtp_cfg=None):
        self.email_to   = email_to
        self.smtp_cfg   = smtp_cfg
        self.cooldowns  = defaultdict(float)   # class_id → last_alert_ts
        self.alert_q    = queue.Queue()
        self._start_worker()

    def _start_worker(self):
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()

    def _worker(self):
        while True:
            try:
                alert = self.alert_q.get(timeout=1)
                self._dispatch(alert)
                self.alert_q.task_done()
            except queue.Empty:
                continue

    def check_and_raise(self, violations: list, frame: np.ndarray, zone="Main"):
        """Called per-frame with list of detected violation class IDs."""
        now = time.time()
        new_violations = []

        for cls_id in set(violations):
            if now - self.cooldowns[cls_id] > ALERT_COOLDOWN:
                self.cooldowns[cls_id] = now
                new_violations.append(cls_id)

        if new_violations:
            names = [VIOLATION_CLASSES.get(c, f"class_{c}") for c in new_violations]
            ts    = datetime.now().isoformat()

            # Save snapshot
            snapshot_name = f"violation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            snapshot_path = SNAPSHOTS_DIR / snapshot_name
            cv2.imwrite(str(snapshot_path), frame)

            entry = {
                "timestamp":  ts,
                "zone":       zone,
                "violations": names,
                "snapshot":   str(snapshot_path),
                "severity":   "Critical" if len(new_violations) > 1 else "Warning"
            }
            append_violation_log(entry)
            self.alert_q.put(entry)

    def _dispatch(self, alert: dict):
        violations = alert["violations"]
        ts         = alert["timestamp"]
        zone       = alert["zone"]
        msg        = f"⚠️  SAFETY VIOLATION | Zone: {zone} | {', '.join(violations)} | {ts}"

        # Console
        log.warning(msg)

        # Email
        if self.email_to and self.smtp_cfg:
            self._send_email(alert)

    def _send_email(self, alert: dict):
        try:
            body = f"""
SafetyEye Violation Alert
==========================
Time     : {alert['timestamp']}
Zone     : {alert['zone']}
Violation: {', '.join(alert['violations'])}
Severity : {alert['severity']}
Snapshot : {alert['snapshot']}

Please take immediate corrective action.
            """.strip()

            msg = MIMEMultipart()
            msg['From']    = self.smtp_cfg['user']
            msg['To']      = self.email_to
            msg['Subject'] = f"[SafetyEye] {alert['severity']} Violation – {alert['zone']}"
            msg.attach(MIMEText(body, 'plain'))

            with smtplib.SMTP_SSL(self.smtp_cfg['host'], self.smtp_cfg['port']) as server:
                server.login(self.smtp_cfg['user'], self.smtp_cfg['password'])
                server.send_message(msg)

            log.info(f"  📧 Email sent to {self.email_to}")
        except Exception as e:
            log.error(f"  ✗ Email failed: {e}")


# ─── Stats Tracker ────────────────────────────────────────────────────────────

class StatsTracker:
    """Tracks rolling compliance stats for the HUD overlay."""

    def __init__(self, window=100):
        self.window      = window
        self.history     = deque(maxlen=window)
        self.total_frames= 0
        self.total_viol  = 0

    def update(self, person_count: int, violation_count: int):
        self.total_frames += 1
        self.total_viol   += violation_count
        self.history.append(violation_count)

    def compliance_pct(self):
        if not self.history:
            return 100.0
        viol_frames = sum(1 for v in self.history if v > 0)
        return max(0.0, 100.0 - (viol_frames / len(self.history) * 100))

    def fps_avg(self, fps_deque):
        if not fps_deque:
            return 0.0
        return sum(fps_deque) / len(fps_deque)


# ─── Frame Annotator ──────────────────────────────────────────────────────────

def draw_detections(frame: np.ndarray, results, stats: StatsTracker) -> tuple:
    """Draw bounding boxes, labels, and HUD on the frame."""
    violations_this_frame = []
    person_count = 0

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        for box in boxes:
            cls_id   = int(box.cls[0])
            conf     = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            color    = CLASS_COLORS.get(cls_id, (200, 200, 200))
            name     = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"cls{cls_id}"
            label    = f"{name} {conf:.2f}"

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            if cls_id in VIOLATION_CLASSES:
                violations_this_frame.append(cls_id)
            if cls_id == 5:  # Person
                person_count += 1

    stats.update(person_count, len(violations_this_frame))
    return frame, violations_this_frame, person_count


def draw_hud(frame: np.ndarray, stats: StatsTracker, fps: float,
             person_count: int, violation_count: int):
    """Draw the HUD overlay (top-left panel)."""
    h, w = frame.shape[:2]
    panel_w, panel_h = 280, 140

    # Semi-transparent panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    compliance = stats.compliance_pct()
    comp_color = (0, 220, 0) if compliance >= 90 else \
                 (0, 200, 200) if compliance >= 75 else (0, 0, 255)

    lines = [
        ("SafetyEye Monitor", (200, 200, 200), 0.55),
        (f"FPS: {fps:.1f}", (180, 180, 180), 0.5),
        (f"People: {person_count}", (255, 255, 100), 0.5),
        (f"Violations: {violation_count}", (100, 100, 255) if violation_count == 0 else (0, 0, 255), 0.5),
        (f"Compliance: {compliance:.1f}%", comp_color, 0.55),
    ]

    for i, (text, color, scale) in enumerate(lines):
        cv2.putText(frame, text, (8, 22 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    # Alert banner
    if violation_count > 0:
        banner = f"  ⚠ VIOLATION DETECTED  "
        bw, bh = 380, 36
        x_off  = w // 2 - bw // 2
        cv2.rectangle(frame, (x_off, 0), (x_off + bw, bh), (0, 0, 200), -1)
        cv2.putText(frame, banner, (x_off + 10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return frame


# ─── Detection Loop ───────────────────────────────────────────────────────────

def run_detection(source, display=True, email_to=None, zone="Main Zone"):
    """Main detection loop."""
    from ultralytics import YOLO

    # Load model
    if not MODEL_PATH.exists():
        log.error(f"Model not found: {MODEL_PATH}")
        log.error("Run milestone2_train.py first!")
        return

    log.info(f"Loading model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    # Email config (edit for your SMTP server)
    smtp_cfg = None
    if email_to:
        smtp_cfg = {
            "host":     os.getenv("SMTP_HOST", "smtp.gmail.com"),
            "port":     int(os.getenv("SMTP_PORT", 465)),
            "user":     os.getenv("SMTP_USER", ""),
            "password": os.getenv("SMTP_PASS", ""),
        }
        if not smtp_cfg["user"]:
            log.warning("SMTP_USER env var not set — email alerts disabled.")
            smtp_cfg = None

    alert_engine = AlertEngine(email_to=email_to, smtp_cfg=smtp_cfg)
    stats        = StatsTracker()

    # Open source
    src = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        log.error(f"Cannot open source: {source}")
        return

    log.info(f"Detection started | source={source} | zone={zone}")
    log.info("Press 'q' to quit, 's' to save snapshot")

    fps_deque = deque(maxlen=30)
    t_prev    = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                log.info("End of stream.")
                break

            # Inference
            results = model(
                frame,
                conf    = CONF_THRESHOLD,
                iou     = NMS_IOU,
                imgsz   = INFERENCE_IMGSZ,
                device  = "cpu",
                verbose = False,
            )

            # Annotate
            frame, violations, person_count = draw_detections(frame, results, stats)

            # FPS
            t_now  = time.time()
            fps    = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now
            fps_deque.append(fps)

            frame = draw_hud(frame, stats, fps, person_count, len(violations))

            # Raise alerts
            if violations:
                alert_engine.check_and_raise(violations, frame.copy(), zone)

            if display:
                cv2.imshow("SafetyEye – Real-Time Detection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    snap = SNAPSHOTS_DIR / f"manual_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(snap), frame)
                    log.info(f"Snapshot saved: {snap}")

    except KeyboardInterrupt:
        log.info("Interrupted by user.")

    finally:
        cap.release()
        if display:
            cv2.destroyAllWindows()

        # Final summary
        log.info("\n── Detection Session Summary ─────────────")
        log.info(f"  Total frames processed : {stats.total_frames}")
        log.info(f"  Total violations found : {stats.total_viol}")
        log.info(f"  Final compliance rate  : {stats.compliance_pct():.1f}%")
        log.info(f"  Violation log          : {VIOLATION_LOG_PATH}")
        log.info(f"  Snapshots              : {SNAPSHOTS_DIR}/")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SafetyEye – Milestone 3 Detection")
    parser.add_argument("--source",     default="0",
                        help="Video source: 0=webcam, path to video file (default: 0)")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless (no OpenCV window)")
    parser.add_argument("--email",      default=None,
                        help="Email address to send violation alerts to")
    parser.add_argument("--zone",       default="Main Zone",
                        help="Zone name for alert logs (default: 'Main Zone')")
    args = parser.parse_args()

    print("=" * 60)
    print("  SafetyEye – Milestone 3: Real-Time Detection")
    print("=" * 60)

    run_detection(
        source  = args.source,
        display = not args.no_display,
        email_to= args.email,
        zone    = args.zone,
    )


if __name__ == "__main__":
    main()