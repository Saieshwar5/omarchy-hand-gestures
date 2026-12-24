"""Coached webcam gesture recorder with audio beeps, live skeleton HUD, and quality checks."""

import argparse
import json
import math
import struct
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import cv2
import numpy as np

from landmarks import HandTracker, draw_hands


def raw_from_result(result) -> np.ndarray:
    """Raw image-space landmarks (2 hands x 21 x 3), NaN when a hand is missing. Slot 0 = Left, 1 = Right."""
    arr = np.full((2, 21, 3), np.nan, dtype=np.float32)
    if result.hand_landmarks:
        for idx, lm_list in enumerate(result.hand_landmarks):
            label = "Right"
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                label = result.handedness[idx][0].category_name
            slot = 0 if label == "Left" else 1
            if not np.isnan(arr[slot, 0, 0]):
                slot = 1 - slot
            arr[slot] = [[lm.x, lm.y, lm.z] for lm in lm_list]
    return arr

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
GESTURES_PATH = ROOT / "gestures.json"
DATA_DIR = ROOT / "data"


class SoundCues:
    """Generates tiny WAV tones and plays them asynchronously via paplay."""

    def __init__(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="gesture_beeps_"))
        self.tick = self._make_wav("tick.wav", freq=520, dur=0.07, vol=0.25)
        self.go = self._make_wav("go.wav", freq=880, dur=0.14, vol=0.35)
        self.done = self._make_wav("done.wav", freq=1046, dur=0.10, vol=0.30)

    def _make_wav(self, name: str, freq: float, dur: float, vol: float) -> Path:
        path = self.tmpdir / name
        sr = 22050
        n = int(sr * dur)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            frames = bytearray()
            for i in range(n):
                env = min(1.0, i / 200.0, (n - i) / 400.0)
                val = int(32767 * vol * env * math.sin(2 * math.pi * freq * i / sr))
                frames += struct.pack("<h", val)
            wf.writeframes(bytes(frames))
        return path

    def play(self, cue: str):
        path = getattr(self, cue, None)
        if path and path.exists():
            subprocess.Popen(
                ["paplay", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def draw_hud(frame, title, subtitle, progress_text, state_text, state_color, ratio=0.0, hands_str=""):
    h, w = frame.shape[:2]
    # Top translucent banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 96), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    cv2.putText(frame, title, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, progress_text, (w - 230, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (56, 189, 248), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle[:90], (16, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (203, 213, 225), 1, cv2.LINE_AA)
    cv2.putText(frame, hands_str, (w - 230, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (74, 222, 128), 1, cv2.LINE_AA)

    # Bottom status bar
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 54), (w, h), (15, 23, 42), -1)
    cv2.addWeighted(overlay2, 0.80, frame, 0.20, 0, frame)
    cv2.putText(
        frame,
        "SPACE: Pause/Resume   |   R: Redo last clip   |   Q: Quit",
        (16, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )

    if state_text:
        if state_text == "RECORDING":
            cv2.rectangle(frame, (4, 4), (w - 4, h - 4), (0, 60, 255), 6)
            bar_w = int((w - 32) * max(0.0, min(1.0, ratio)))
            cv2.rectangle(frame, (16, 82), (w - 16, 92), (51, 65, 85), -1)
            cv2.rectangle(frame, (16, 82), (16 + bar_w, 92), (0, 90, 255), -1)
            cv2.putText(frame, "REC", (w - 95, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 60, 255), 3, cv2.LINE_AA)
        else:
            sz, _ = cv2.getTextSize(state_text, cv2.FONT_HERSHEY_SIMPLEX, 2.2, 5)
            tx = (w - sz[0]) // 2
            ty = (h + sz[1]) // 2
            cv2.putText(frame, state_text, (tx + 2, ty + 2), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 7, cv2.LINE_AA)
            cv2.putText(frame, state_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 2.2, state_color, 5, cv2.LINE_AA)


def run_camera_test(camera_idx: int, seconds: float = 6.0):
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera /dev/video{camera_idx}")
        return 1
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracker = HandTracker(MODEL_PATH)
    win = "Omarchy Gestures - Camera Test"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)

    t0 = time.monotonic()
    frames = 0
    hand_frames = 0
    print(f"Camera test running for {seconds:.0f}s — hold your hand(s) in front of the webcam! (Press Q to close early)")
    while time.monotonic() - t0 < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        _, result, status = tracker.process(frame)
        draw_hands(frame, result)
        frames += 1
        if status["num_hands"] > 0:
            hand_frames += 1
        rem = max(0.0, seconds - (time.monotonic() - t0))
        hands_str = f"Hands: {status['num_hands']}"
        draw_hud(
            frame,
            "CAMERA & HAND TRACKING TEST",
            "Raise 1 or 2 hands so you see the green skeleton overlay.",
            f"Left: {rem:.1f}s",
            "",
            (56, 189, 248),
            hands_str=hands_str,
        )
        cv2.imshow(win, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break

    elapsed = max(time.monotonic() - t0, 1e-3)
    tracker.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"TEST COMPLETE: {frames} frames in {elapsed:.1f}s ({frames / elapsed:.1f} FPS), hands detected in {hand_frames}/{frames} frames.")
    return 0


def record_batch(gesture_key: str, count: int, mode: str, frames_override: int | None, camera_idx: int, prep_sec: float):
    cfg = json.loads(GESTURES_PATH.read_text())
    if gesture_key not in cfg["gestures"]:
        print(f"ERROR: Unknown gesture '{gesture_key}'. Available: {list(cfg['gestures'].keys())}")
        return 1

    g = cfg["gestures"][gesture_key]
    target_frames = frames_override or g.get("frames", cfg["default_frames"])
    out_dir = DATA_DIR / gesture_key
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(out_dir.glob(f"{mode}_*.npy"))
    print(f"Recording '{gesture_key}' ({g['name']}) | mode={mode} | target={count} clips x {target_frames} frames")
    print(f"Already in folder ({mode}): {len(existing)} clips")
    print(f"Instruction: {g['instruction']}")

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera /dev/video{camera_idx}")
        return 1
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracker = HandTracker(MODEL_PATH)
    cues = SoundCues()
    win = f"Omarchy Gestures - {g['name']}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)

    saved_files: list[Path] = []
    clip_qualities: list[float] = []
    paused = False

    # Initial get-ready countdown (gives user time to get into sitting/standing position)
    init_sec = 4.0 if mode == "standing" else 3.0
    state = "INIT"
    state_t0 = time.monotonic()
    last_beep_int = -1
    buf: list[np.ndarray] = []
    hand_hits = 0

    while len(saved_files) < count:
        ok, frame = cap.read()
        if not ok:
            print("ERROR: Webcam frame read failed.")
            break
        frame = cv2.flip(frame, 1)
        feat, result, status = tracker.process(frame)
        draw_hands(frame, result)

        hands_str = f"L:{'OK' if status['has_left'] else '--'}  R:{'OK' if status['has_right'] else '--'}"
        title = f"{gesture_key.upper()} ({mode.upper()})"
        progress = f"Clip {len(saved_files)} / {count}"

        now = time.monotonic()
        if paused:
            draw_hud(frame, title, g["instruction"], progress, "PAUSED", (250, 204, 21), hands_str=hands_str)
        elif state == "INIT":
            rem = init_sec - (now - state_t0)
            sec_i = math.ceil(rem)
            if sec_i != last_beep_int and sec_i > 0:
                cues.play("tick")
                last_beep_int = sec_i
            if rem <= 0:
                state = "PREP"
                state_t0 = now
                last_beep_int = -1
            draw_hud(frame, title, g["instruction"], progress, f"GET READY: {max(1, sec_i)}", (56, 189, 248), hands_str=hands_str)
        elif state == "PREP":
            rem = prep_sec - (now - state_t0)
            sec_i = math.ceil(rem)
            if sec_i != last_beep_int and sec_i > 0:
                cues.play("tick")
                last_beep_int = sec_i
            if rem <= 0:
                state = "REC"
                buf = []
                raw_buf = []
                hand_hits = 0
                tracker.reset_motion()
                cues.play("go")
            draw_hud(frame, title, g["instruction"], progress, f"{max(1, sec_i)}", (250, 204, 21), hands_str=hands_str)
        elif state == "REC":
            buf.append(feat)
            raw_buf.append(raw_from_result(result))
            if status["num_hands"] > 0:
                hand_hits += 1
            ratio = len(buf) / float(target_frames)
            draw_hud(frame, title, g["instruction"], progress, "RECORDING", (0, 60, 255), ratio=ratio, hands_str=hands_str)
            if len(buf) >= target_frames:
                arr = np.stack(buf, axis=0).astype(np.float32)
                ts_tag = int(time.time() * 1000)
                fname = out_dir / f"{mode}_{ts_tag}_{len(saved_files)+1:03d}.npy"
                np.save(fname, arr)
                raw_dir = ROOT / "data_raw" / gesture_key
                raw_dir.mkdir(parents=True, exist_ok=True)
                np.save(raw_dir / fname.name, np.stack(raw_buf, axis=0).astype(np.float32))
                saved_files.append(fname)
                q = hand_hits / float(target_frames)
                clip_qualities.append(q)
                cues.play("done")
                print(f"  Saved {fname.name} | shape={arr.shape} | hand_coverage={q*100:.0f}%")
                state = "PREP"
                state_t0 = time.monotonic()
                last_beep_int = -1

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            print("Stopped early by user.")
            break
        elif key == ord(" "):
            paused = not paused
            if not paused:
                state = "PREP"
                state_t0 = time.monotonic()
                last_beep_int = -1
        elif key == ord("r") and saved_files:
            removed = saved_files.pop()
            clip_qualities.pop()
            removed.unlink(missing_ok=True)
            (ROOT / "data_raw" / gesture_key / removed.name).unlink(missing_ok=True)
            print(f"  Deleted last clip ({removed.name}) — redoing!")
            state = "PREP"
            state_t0 = time.monotonic()
            last_beep_int = -1

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()

    total_now = len(list(out_dir.glob("*.npy")))
    avg_cov = (sum(clip_qualities) / len(clip_qualities) * 100.0) if clip_qualities else 0.0
    low_cov = sum(1 for q in clip_qualities if q < 0.5)
    print("\n=== BATCH QUALITY REPORT ===")
    print(f"Gesture: {gesture_key} ({g['name']})")
    print(f"Saved this run: {len(saved_files)} clips | Total in folder: {total_now} clips")
    print(f"Average hand coverage: {avg_cov:.1f}% | Low-hand clips (<50%): {low_cov}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Coached Omarchy Gesture Recorder")
    parser.add_argument("--test-only", action="store_true", help="Run a quick camera + hand tracking test")
    parser.add_argument("--test-seconds", type=float, default=6.0)
    parser.add_argument("--gesture", type=str, help="Gesture key from gestures.json (e.g. 01_shutdown)")
    parser.add_argument("--count", type=int, default=30, help="Number of clips to record")
    parser.add_argument("--mode", choices=["sitting", "standing"], default="sitting")
    parser.add_argument("--frames", type=int, default=None, help="Override frames per clip")
    parser.add_argument("--prep", type=float, default=1.2, help="Seconds between clips")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    args = parser.parse_args()

    if args.test_only:
        raise SystemExit(run_camera_test(args.camera, args.test_seconds))
    if not args.gesture:
        parser.error("--gesture is required unless --test-only is set")
    raise SystemExit(record_batch(args.gesture, args.count, args.mode, args.frames, args.camera, args.prep))


if __name__ == "__main__":
    main()
