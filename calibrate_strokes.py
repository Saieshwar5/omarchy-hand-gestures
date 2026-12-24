"""Interactive personal stroke calibrator (`gestures calibrate`).
Records 4 natural Left Sweeps and 4 Right Sweeps, measures your actual travel & speed,
and saves tuned thresholds to stroke_config.json.
"""

import time
from pathlib import Path

import cv2
import numpy as np

from landmarks import HandTracker, draw_hands
from stroke_engine import StrokeConfig, palm_metrics, raw_from_mediapipe

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
CFG_PATH = ROOT / "stroke_config.json"


def capture_sweeps(cap, tracker, win, prompt: str, expect_sign: int, reps: int = 4):
    travels, peaks = [], []
    print(f"\n{prompt} ({reps} reps)")
    last_x = [None, None]
    seg_x0 = [None, None]
    seg_t0 = [0.0, 0.0]
    seg_peak = [0.0, 0.0]
    seg_palm = [0.15, 0.15]
    cooldown_until = 0.0

    while len(travels) < reps:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        _, result, _ = tracker.process(frame)
        raw = raw_from_mediapipe(result)
        now = time.monotonic()

        for slot in (0, 1):
            pts = raw[slot]
            if not np.isnan(pts[0, 0]) and now >= cooldown_until:
                cx, cy, palm, _ = palm_metrics(pts)
                if last_x[slot] is not None:
                    vx = (cx - last_x[slot]) / (0.033 * max(palm, 0.04))
                    if seg_x0[slot] is None:
                        if vx * expect_sign > 1.6:
                            seg_x0[slot] = cx
                            seg_t0[slot] = now
                            seg_peak[slot] = abs(vx)
                            seg_palm[slot] = palm
                    else:
                        seg_peak[slot] = max(seg_peak[slot], abs(vx))
                        disp = (cx - seg_x0[slot]) * expect_sign / max(seg_palm[slot], 0.04)
                        if vx * expect_sign < 0.4 or (now - seg_t0[slot]) > 0.8:
                            if disp >= 0.8:
                                travels.append(disp)
                                peaks.append(seg_peak[slot])
                                print(f"  Rep {len(travels)}/{reps}: travel={disp:.2f}p, peak={seg_peak[slot]:.1f}p/s")
                                cooldown_until = now + 0.8
                            seg_x0[slot] = None
                last_x[slot] = cx
            else:
                last_x[slot] = None
                seg_x0[slot] = None

        draw_hands(frame, result)
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 80), (15, 23, 42), -1)
        cv2.putText(frame, f"CALIBRATE ({len(travels)}/{reps}): {prompt}", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (74, 222, 128), 2, cv2.LINE_AA)
        cv2.putText(frame, "Sweep naturally, relax hand back, repeat. Press Q to cancel.", (14, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (203, 213, 225), 1, cv2.LINE_AA)
        cv2.imshow(win, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            return None, None
    return travels, peaks


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("ERROR: Could not open /dev/video0 (run 'gestures stop' first)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracker = HandTracker(MODEL_PATH)
    win = "Omarchy Gestures - Calibrate"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 840, 630)

    try:
        tl, pl = capture_sweeps(cap, tracker, win, "ANY hand sweep RIGHT -> LEFT", expect_sign=-1, reps=4)
        if tl is None:
            return
        tr, pr = capture_sweeps(cap, tracker, win, "ANY hand sweep LEFT -> RIGHT", expect_sign=+1, reps=4)
        if tr is None:
            return
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    all_t = tl + tr
    all_p = pl + pr
    cfg = StrokeConfig.load(CFG_PATH)
    cfg.min_travel_h = round(max(0.95, min(2.0, float(np.percentile(all_t, 20)) * 0.72)), 2)
    cfg.min_peak_speed = round(max(1.6, min(3.5, float(np.percentile(all_p, 20)) * 0.65)), 2)
    cfg.save(CFG_PATH)
    print(f"\nSaved personal calibration to {CFG_PATH}:")
    print(f"  min_travel_h={cfg.min_travel_h} palm units | min_peak_speed={cfg.min_peak_speed} palm/s")


if __name__ == "__main__":
    main()
