"""Record a continuous natural webcam stream (raw landmarks + 137-dim features + timestamps) for offline stroke replay & tuning."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from landmarks import HandTracker, draw_hands
from record_gesture import raw_from_result

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
OUT_DIR = ROOT / "data_raw" / "_streams"


def main():
    parser = argparse.ArgumentParser(description="Continuous stream recorder for stroke engine testing")
    parser.add_argument("--name", type=str, default="natural_session")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Could not open /dev/video{args.camera}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracker = HandTracker(MODEL_PATH)
    win = f"Omarchy Gestures - Stream ({args.name})"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)

    raw_frames, feat_frames, timestamps = [], [], []
    t0 = time.monotonic()

    print(f"Recording continuous stream '{args.name}' for {args.seconds:.0f}s (Press Q to stop early)...")
    try:
        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= args.seconds:
                break
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            feat, result, status = tracker.process(frame)
            raw = raw_from_result(result)

            raw_frames.append(raw)
            feat_frames.append(feat)
            timestamps.append(elapsed)

            draw_hands(frame, result)
            h, w = frame.shape[:2]
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 84), (15, 23, 42), -1)
            cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
            rem = max(0.0, args.seconds - elapsed)

            # Live phase cue for the 60s guided calibration stream
            if elapsed < 20:
                cue = "0-20s: NORMAL LIFE (type, talk with hands, stretch, touch face)"
            elif elapsed < 30:
                cue = "20-30s: 4x LEFT HAND sweep RIGHT -> LEFT"
            elif elapsed < 40:
                cue = "30-40s: 4x RIGHT HAND sweep LEFT -> RIGHT"
            elif elapsed < 50:
                cue = "40-50s: 4x BOTH HANDS PUSH TOGETHER (Zoom Out)"
            else:
                cue = "50-60s: 4x BOTH HANDS PULL APART (Zoom In)"

            cv2.putText(frame, f"STREAM: {args.name.upper()}  |  {rem:.1f}s left", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, cue, (14, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (74, 222, 128), 1, cv2.LINE_AA)
            cv2.imshow(win, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    out_path = OUT_DIR / f"{args.name}_{int(time.time())}.npz"
    np.savez_compressed(
        out_path,
        raw=np.stack(raw_frames, axis=0).astype(np.float32),
        feat=np.stack(feat_frames, axis=0).astype(np.float32),
        ts=np.array(timestamps, dtype=np.float64),
    )
    print(f"Saved stream: {out_path} ({len(timestamps)} frames, {timestamps[-1]:.1f}s, {len(timestamps)/max(timestamps[-1],1e-3):.1f} FPS)")


if __name__ == "__main__":
    main()
