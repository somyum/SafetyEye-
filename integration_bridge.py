"""
SafetyEye - Integration Bridge (Windows Fixed)
===============================================
Waits for dashboard Start Monitoring signal before opening webcam.
Fixed for Windows file permission issues.
"""

import os
import cv2
import json
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# ─── Paths ────────────────────────────────────────────────────────────────────

CONTROL_PATH       = Path("logs/control.json")
LIVE_STATE_PATH    = Path("logs/live_state.json")
VIOLATION_LOG_PATH = Path("logs/violation_log.json")
SNAPSHOTS_DIR      = Path("snapshots")
MODEL_PATH         = Path("models/safetyeye_best.pt")

Path("logs").mkdir(exist_ok=True)
SNAPSHOTS_DIR.mkdir(exist_ok=True)

CLASS_NAMES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask",
    "NO-Safety Vest", "Person", "Safety Cone",
    "Safety Vest", "machinery", "vehicle"
]
VIOLATION_IDS = {2, 3, 4}

# ─── File Helpers (Windows safe) ──────────────────────────────────────────────

def read_control():
    try:
        if CONTROL_PATH.exists():
            with open(CONTROL_PATH, 'r') as f:
                data = json.load(f)
            # Filter out invalid zones
            valid_zones = [
                "Assembly Line A", "Assembly Line B", "Warehouse",
                "Loading Dock", "Office Floor 1", "Parking Area"
            ]
            if "zones" in data:
                data["zones"] = [z for z in data["zones"] if z in valid_zones]
                if not data["zones"]:
                    data["zones"] = ["Assembly Line A"]
            return data
    except Exception:
        pass
    return {"monitoring": False, "source": "0", "zones": ["Assembly Line A"]}

def write_control(data: dict):
    try:
        with open(CONTROL_PATH, 'w') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"  Warning: Could not write control: {e}")

def write_live_state(state: dict):
    """Windows-safe file write — no temp file rename."""
    try:
        with open(LIVE_STATE_PATH, 'w') as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print(f"  Warning: Could not write live state: {e}")

def read_violation_log():
    try:
        if VIOLATION_LOG_PATH.exists():
            with open(VIOLATION_LOG_PATH, 'r') as f:
                return json.load(f)
    except Exception:
        pass
    return []

def append_violation_log(alert: dict):
    log_data = read_violation_log()
    log_data.append(alert)
    log_data = log_data[-500:]
    try:
        with open(VIOLATION_LOG_PATH, 'w') as f:
            json.dump(log_data, f, indent=2)
    except Exception as e:
        print(f"  Warning: Could not write violation log: {e}")

# ─── Alert System ─────────────────────────────────────────────────────────────

ALERT_COOLDOWNS = defaultdict(float)

def maybe_log_alert(violations, zone, frame):
    now = time.time()
    new = [v for v in set(violations) if now - ALERT_COOLDOWNS[v] > 30]
    if not new:
        return None

    for v in new:
        ALERT_COOLDOWNS[v] = now

    ts   = datetime.now().isoformat()
    snap = SNAPSHOTS_DIR / f"violation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"

    try:
        cv2.imwrite(str(snap), frame)
    except Exception:
        snap = Path("snapshots/none.jpg")

    alert = {
        "timestamp":  ts,
        "zone":       zone,
        "violations": new,
        "severity":   "Critical" if len(new) > 1 else "Warning",
        "snapshot":   str(snap),
    }
    append_violation_log(alert)
    print(f"  ALERT | {zone} | {', '.join(new)} | {ts}")
    return alert

# ─── Compliance Calculator ────────────────────────────────────────────────────

def compute_compliance(results):
    counts = defaultdict(int)
    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            counts[int(box.cls[0])] += 1

    person_count = counts[5]

    hardhat_ok = counts[0]; hardhat_no = counts[2]
    total_h    = hardhat_ok + hardhat_no
    helmet     = (hardhat_ok / total_h * 100) if total_h > 0 else 100.0
    violations = ["NO-Hardhat"] * hardhat_no

    mask_ok = counts[1]; mask_no = counts[3]
    total_m = mask_ok + mask_no
    mask    = (mask_ok / total_m * 100) if total_m > 0 else 100.0
    violations += ["NO-Mask"] * mask_no

    vest_ok = counts[7]; vest_no = counts[4]
    total_v = vest_ok + vest_no
    vest    = (vest_ok / total_v * 100) if total_v > 0 else 100.0
    violations += ["NO-Safety Vest"] * vest_no

    return {
        "person_count":      person_count,
        "helmet_compliance": round(helmet, 1),
        "mask_compliance":   round(mask, 1),
        "vest_compliance":   round(vest, 1),
        "violations":        violations,
    }

# ─── Main Bridge ──────────────────────────────────────────────────────────────

def run_bridge(display=True):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Run: pip install ultralytics")
        return

    if not MODEL_PATH.exists():
        print(f"  ERROR: Model not found at {MODEL_PATH}")
        print("  Run milestone2_train.py first.")
        return

    print("=" * 55)
    print("  SafetyEye Bridge — Waiting for dashboard signal...")
    print("  Start dashboard: streamlit run app.py")
    print("  Then click START MONITORING in the dashboard")
    print("=" * 55)

    model            = YOLO(str(MODEL_PATH))
    cap              = None
    start_ts         = None
    frame_num        = 0
    total_violations = 0

    # Write initial idle state so dashboard knows bridge is running
    write_live_state({
        "monitoring":        False,
        "total_people":      0,
        "active_violations": 0,
        "zones":             {},
        "recent_alerts":     [],
        "session_stats": {
            "total_frames":     0,
            "total_violations": 0,
            "uptime_seconds":   0,
        },
        "last_updated": datetime.now().isoformat(),
        "bridge_alive": True,
    })
    print("  Bridge ready — live_state.json written successfully")

    try:
        while True:
            ctrl = read_control()

            # ── MONITORING OFF ────────────────────────────────────────────
            if not ctrl.get("monitoring", False):
                if cap is not None:
                    print("\n  Monitoring stopped — releasing webcam.")
                    cap.release()
                    if display:
                        cv2.destroyAllWindows()
                    cap = None

                write_live_state({
                    "monitoring":        False,
                    "total_people":      0,
                    "active_violations": 0,
                    "zones":             {},
                    "recent_alerts":     list(reversed(read_violation_log()[-10:])),
                    "session_stats": {
                        "total_frames":     frame_num,
                        "total_violations": total_violations,
                        "uptime_seconds":   int(time.time() - start_ts) if start_ts else 0,
                    },
                    "last_updated": datetime.now().isoformat(),
                    "bridge_alive": True,
                })
                time.sleep(0.5)
                continue

            # ── MONITORING ON ─────────────────────────────────────────────
            source = ctrl.get("source", "0")
            zones  = ctrl.get("zones", ["Assembly Line A"])

            if not zones:
                zones = ["Assembly Line A"]

            # Open camera
            if cap is None:
                print(f"\n  Starting monitoring | source={source} | zones={zones}")
                src = int(source) if str(source).isdigit() else str(source)
                cap = cv2.VideoCapture(src)

                if not cap.isOpened():
                    print(f"  ERROR: Cannot open camera source: {source}")
                    print("  Check that your webcam is connected and not in use.")
                    write_control({**ctrl, "monitoring": False})
                    cap = None
                    time.sleep(2)
                    continue

                start_ts         = time.time()
                frame_num        = 0
                total_violations = 0
                print("  Camera opened successfully!")

            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("  Stream ended or frame read failed.")
                write_control({**ctrl, "monitoring": False})
                cap.release()
                cap = None
                continue

            frame_num += 1
            zone = zones[frame_num % len(zones)]

            # Run inference
            results = model(
                frame, conf=0.45, iou=0.45,
                imgsz=416, device="cpu", verbose=False
            )
            det = compute_compliance(results)

            # Log violations
            if det["violations"]:
                total_violations += len(det["violations"])
                maybe_log_alert(det["violations"], zone, frame.copy())

            # Build zone states
            zone_states = {}
            for z in zones:
                zone_states[z] = {
                    "occupancy":          det["person_count"] if z == zone else 0,
                    "helmet_compliance":  det["helmet_compliance"],
                    "vest_compliance":    det["vest_compliance"],
                    "mask_compliance":    det["mask_compliance"],
                    "overall_compliance": round(np.mean([
                        det["helmet_compliance"],
                        det["vest_compliance"],
                        det["mask_compliance"],
                    ]), 1),
                    "recent_violations":  det["violations"],
                }

            # Write live state to file (dashboard reads this)
            write_live_state({
                "monitoring":        True,
                "total_people":      det["person_count"],
                "active_violations": len(det["violations"]),
                "zones":             zone_states,
                "recent_alerts":     list(reversed(read_violation_log()[-10:])),
                "session_stats": {
                    "total_frames":     frame_num,
                    "total_violations": total_violations,
                    "uptime_seconds":   int(time.time() - start_ts),
                },
                "last_updated": datetime.now().isoformat(),
                "bridge_alive": True,
            })

            # Show annotated window
            if display:
                annotated = results[0].plot()
                cv2.putText(
                    annotated, f"Zone: {zone}  Frame: {frame_num}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
                )
                viol_text = f"Violations: {len(det['violations'])}"
                color     = (0, 0, 255) if det["violations"] else (0, 255, 0)
                cv2.putText(annotated, viol_text, (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.imshow("SafetyEye — Live Detection (press Q to stop)", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    write_control({**ctrl, "monitoring": False})

    except KeyboardInterrupt:
        print("\n  Bridge stopped by user (Ctrl+C).")

    except Exception as e:
        print(f"\n  Unexpected error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if cap:
            cap.release()
        if display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        write_live_state({
            "monitoring":  False,
            "bridge_alive": False,
            "last_updated": datetime.now().isoformat(),
            "zones": {},
            "recent_alerts": [],
            "total_people": 0,
            "active_violations": 0,
            "session_stats": {
                "total_frames":     frame_num,
                "total_violations": total_violations,
                "uptime_seconds":   int(time.time() - start_ts) if start_ts else 0,
            },
        })
        print(f"  Session ended | Frames: {frame_num} | Violations: {total_violations}")

# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SafetyEye Integration Bridge")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless without OpenCV window")
    args = parser.parse_args()
    run_bridge(display=not args.no_display)