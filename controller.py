"""Omarchy Hand Gesture Controller (Final Lean Dual-Brain Edition):
  - Brain 1 (0.2s Instant Static Pose MLP):  10 core static poses
      1) ☝️  Mute / Unmute
      2) ✋  Play / Pause (Native MPRIS: YouTube/Chrome/Spotify)
      3) 👍  Volume +10% (hold-to-repeat)
      4) 👎  Volume -10% (hold-to-repeat)
      5) 👈  Left Workspace (3 -> 2 -> 1, hold-to-repeat)
      6) 👉  Right Workspace (1 -> 2 -> 3, hold-to-repeat)
      7) 🤙  Voice Transcript / Dictation (omarchy-dictation toggle)
      8) 👌  Press Enter / Submit Prompt (wtype Return)
      9) ✌️  Focus / Open AI Agent (Antigravity)
     10) X   Lock Screen (omarchy system lock)
  - Brain 2 (1.0s Deliberate Motion Net):
     11) Both hands open -> close x2 -> Shutdown (5s cancelable countdown)
"""

import argparse
import collections
import json
import math
import shutil
import struct
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from landmarks import HandTracker, draw_hands

ROOT = Path(__file__).resolve().parent
LANDMARKER_PATH = ROOT / "models" / "hand_landmarker.task"
STATIC_ONNX = ROOT / "models" / "static_pose_v4.onnx"
DYNAMIC_ONNX = ROOT / "models" / "dynamic_motion_v4.onnx"

STATIC_CLASSES = [
    "00_neutral",
    "03_lock",
    "06_play_pause",
    "07_mute",
    "08_vol_up",
    "09_vol_down",
    "10_bri_up",
    "11_bri_down",
    "18_open_agent",
    "19_transcript",
    "20_enter_submit",
    "21_point_left",
    "22_point_right",
]

DYNAMIC_CLASSES = [
    "00_neutral",
    "01_shutdown",
]

SEQ_LEN = 30
STATIC_VOTE_WINDOW = 6  # ~0.20s at 30 FPS

STATIC_THRESH = {
    "03_lock": 0.92,
    "06_play_pause": 0.95,
    "07_mute": 0.86,
    "08_vol_up": 0.78,
    "09_vol_down": 0.78,
    "10_bri_up": 0.84,
    "11_bri_down": 0.84,
    "18_open_agent": 0.90,
    "19_transcript": 0.88,
    "20_enter_submit": 0.88,
    "21_point_left": 0.84,
    "22_point_right": 0.84,
}

# Steppers repeat smoothly while held; toggles use Release-to-Retrigger
HOLD_REPEAT_INTERVAL = {
    "08_vol_up": 0.45,
    "09_vol_down": 0.45,
    "10_bri_up": 0.45,
    "11_bri_down": 0.45,
    "21_point_left": 0.65,
    "22_point_right": 0.65,
}

ONE_HAND_STATIC = {"08_vol_up", "09_vol_down"}
TWO_HAND_STATIC = {"03_lock", "10_bri_up", "11_bri_down"}


class AudioFeedback:
    """Crisp subtle audio ticks for standing hands-free confirmation."""

    def __init__(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="omarchy_gestures_sfx_"))
        self.click = self._make_wav("click.wav", freq=920, dur=0.040, vol=0.18)
        self.mode = self._make_wav("mode.wav", freq=660, dur=0.065, vol=0.22)
        self.warn = self._make_wav("warn.wav", freq=440, dur=0.140, vol=0.28)

    def _make_wav(self, name: str, freq: float, dur: float, vol: float) -> Path:
        p = self.tmpdir / name
        sr = 22050
        n = int(sr * dur)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            buf = bytearray()
            for i in range(n):
                env = min(1.0, i / 120.0, (n - i) / 300.0)
                val = int(32767 * vol * env * math.sin(2 * math.pi * freq * i / sr))
                buf += struct.pack("<h", val)
            wf.writeframes(bytes(buf))
        return p

    def play(self, kind: str = "click"):
        p = getattr(self, kind, None)
        if p and p.exists() and shutil.which("paplay"):
            subprocess.Popen(["paplay", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def notify(title: str, body: str = "", urgency: str = "normal", timeout_ms: int = 1200):
    if shutil.which("notify-send"):
        subprocess.Popen(
            ["notify-send", "-u", urgency, "-t", str(timeout_ms), title, body],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def run_cmd(cmd: list[str], dry_run: bool = False):
    cmd_str = " ".join(cmd)
    if dry_run:
        print(f"[DRY-RUN] Would run: {cmd_str}")
        notify("Gesture (Dry-Run)", cmd_str, timeout_ms=1200)
        return
    print(f"[EXEC] {cmd_str}")
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def mpris_play_pause(dry_run: bool = False):
    if dry_run:
        print("[DRY-RUN] Would call MPRIS PlayPause")
        return
    if shutil.which("playerctl"):
        run_cmd(["playerctl", "play-pause"], dry_run=False)
        return
    try:
        out = subprocess.check_output(
            ["busctl", "--user", "list", "--no-legend"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        )
        players = [
            line.split()[0]
            for line in out.splitlines()
            if line.strip().startswith("org.mpris.MediaPlayer2.")
        ]
        if not players:
            notify("Play / Pause", "No active media player found", timeout_ms=1200)
            return
        target = players[0]
        for p in players:
            try:
                st = subprocess.check_output(
                    [
                        "busctl", "--user", "get-property", p,
                        "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player", "PlaybackStatus",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=0.5,
                )
                if "Playing" in st:
                    target = p
                    break
            except Exception:
                pass
        print(f"[EXEC] MPRIS PlayPause -> {target}")
        subprocess.Popen(
            [
                "busctl", "--user", "call", target,
                "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player", "PlayPause",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"[ERROR] MPRIS PlayPause failed: {e}")


def get_active_workspace_id() -> int:
    try:
        out = subprocess.check_output(["hyprctl", "activeworkspace", "-j"], text=True, stderr=subprocess.DEVNULL, timeout=1.0)
        return int(json.loads(out).get("id", 1))
    except Exception:
        return 1


def switch_workspace(delta: int, sfx: AudioFeedback, dry_run: bool = False):
    sfx.play("click")
    cur = get_active_workspace_id()
    target = max(1, min(10, cur + delta))
    if target != cur:
        run_cmd(["hyprctl", "dispatch", f'hl.dsp.focus({{ workspace = "{target}" }})'], dry_run)
        notify(f"Workspace {target}", f"{cur} -> {target}", timeout_ms=850)


def passes_shutdown_guard(seq_arr: np.ndarray) -> bool:
    has_l = seq_arr[:, 135] > 0.5
    has_r = seq_arr[:, 136] > 0.5
    both_ratio = float(np.mean(has_l & has_r))
    tip_cols_l = [i * 3 + c for i in (8, 12, 16, 20) for c in (0, 1)]
    tip_cols_r = [63 + i * 3 + c for i in (8, 12, 16, 20) for c in (0, 1)]
    motion_l = float(np.std(seq_arr[has_l][:, tip_cols_l])) if np.sum(has_l) > 4 else 0.0
    motion_r = float(np.std(seq_arr[has_r][:, tip_cols_r])) if np.sum(has_r) > 4 else 0.0
    return both_ratio >= 0.55 and motion_l >= 0.14 and motion_r >= 0.14


def execute_static_action(cls_name: str, sfx: AudioFeedback, dry_run: bool):
    if cls_name == "03_lock":
        sfx.play("mode")
        run_cmd(["omarchy", "system", "lock"], dry_run)
    elif cls_name == "06_play_pause":
        sfx.play("click")
        mpris_play_pause(dry_run)
    elif cls_name == "07_mute":
        sfx.play("click")
        run_cmd(["omarchy-audio-output-volume", "mute-toggle"], dry_run)
    elif cls_name == "08_vol_up":
        sfx.play("click")
        run_cmd(["omarchy-audio-output-volume", "+10"], dry_run)
    elif cls_name == "09_vol_down":
        sfx.play("click")
        run_cmd(["omarchy-audio-output-volume", "-10"], dry_run)
    elif cls_name == "10_bri_up":
        sfx.play("click")
        run_cmd(["omarchy-brightness-display", "+10%"], dry_run)
    elif cls_name == "11_bri_down":
        sfx.play("click")
        run_cmd(["omarchy-brightness-display", "10%-"], dry_run)
    elif cls_name == "18_open_agent":
        sfx.play("mode")
        run_cmd(["omarchy-launch-or-focus", "^antigravity$", "antigravity"], dry_run)
        notify("AI Agent", "Focused Antigravity", timeout_ms=1000)
    elif cls_name == "19_transcript":
        sfx.play("mode")
        run_cmd(["omarchy-dictation", "toggle"], dry_run)
        notify("Voice Transcript", "Toggled Dictation", timeout_ms=1100)
    elif cls_name == "20_enter_submit":
        sfx.play("click")
        run_cmd(["wtype", "-k", "Return"], dry_run)
        notify("Submit", "Pressed Enter", timeout_ms=850)
    elif cls_name == "21_point_left":
        switch_workspace(-1, sfx, dry_run)
    elif cls_name == "22_point_right":
        switch_workspace(+1, sfx, dry_run)


def main():
    parser = argparse.ArgumentParser(description="Omarchy Lean Dual-Brain Hand Gesture Controller")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--enable-power", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    if not STATIC_ONNX.exists() or not DYNAMIC_ONNX.exists():
        raise SystemExit(f"ERROR: Missing ONNX models in {ROOT / 'models'}")

    static_sess = ort.InferenceSession(str(STATIC_ONNX), providers=["CPUExecutionProvider"])
    static_in = static_sess.get_inputs()[0].name
    dynamic_sess = ort.InferenceSession(str(DYNAMIC_ONNX), providers=["CPUExecutionProvider"])
    dynamic_in = dynamic_sess.get_inputs()[0].name

    tracker = HandTracker(LANDMARKER_PATH)
    sfx = AudioFeedback()

    def open_cam():
        c = cv2.VideoCapture(args.camera)
        if c.isOpened():
            c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            c.set(cv2.CAP_PROP_FPS, 30)
        return c

    cap = open_cam()
    if not cap.isOpened():
        print(f"[WARN] Camera /dev/video{args.camera} busy at startup — retrying...")

    win = "Omarchy Hand Gestures (Core 11)"
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 840, 630)

    seq_buf = collections.deque(maxlen=SEQ_LEN)
    static_prob_buf = collections.deque(maxlen=STATIC_VOTE_WINDOW)

    latched_toggle = None
    release_frames = 0
    last_static_fire: dict[str, float] = {}

    shut_streak = 0
    last_shut_fire = 0.0
    pending_shutdown = None  # (fire_at, started_at)
    suppress_static_until = 0.0

    last_hand_seen = time.monotonic()
    read_failures = 0
    last_banner = "Omarchy Gestures Active (Core 11)"
    banner_until = time.monotonic() + 3.0

    notify("Omarchy Gestures Active", "11 Core Reliable Gestures Ready", timeout_ms=2000)
    print(f"Omarchy Gesture Controller (Core 11) started | dry_run={args.dry_run} | enable_power={args.enable_power} | headless={args.no_window}")

    try:
        while True:
            if not cap.isOpened():
                time.sleep(2.0)
                cap = open_cam()
                continue
            ok, frame = cap.read()
            if not ok:
                read_failures += 1
                if read_failures >= 15:
                    print("[WARN] Camera read failed repeatedly — reconnecting...")
                    cap.release()
                    read_failures = 0
                    seq_buf.clear()
                    static_prob_buf.clear()
                    time.sleep(2.0)
                    cap = open_cam()
                else:
                    time.sleep(0.04)
                continue
            read_failures = 0
            frame = cv2.flip(frame, 1)
            feat, result, status = tracker.process(frame)
            now = time.monotonic()

            if status["num_hands"] > 0:
                last_hand_seen = now
            else:
                static_prob_buf.clear()
                latched_toggle = None
                release_frames = 0
                if args.no_window and pending_shutdown is None and (now - last_hand_seen > 4.0):
                    time.sleep(0.03)

            # Pending Shutdown countdown (5s, cancel by raising BOTH hands after 1s)
            if pending_shutdown is not None:
                fire_at, started_at = pending_shutdown
                rem = fire_at - now
                if (now - started_at) >= 1.0 and result.hand_landmarks and len(result.hand_landmarks) == 2:
                    pending_shutdown = None
                    sfx.play("mode")
                    notify("Shutdown Cancelled", "", timeout_ms=1800)
                    print("[CANCELLED] 01_shutdown")
                    seq_buf.clear()
                    static_prob_buf.clear()
                    suppress_static_until = now + 1.0
                    continue
                if rem <= 0:
                    if args.enable_power:
                        run_cmd(["omarchy", "system", "shutdown"], args.dry_run)
                    else:
                        notify("Shutdown (Safe Mode)", "Pass --enable-power")
                    last_shut_fire = now
                    pending_shutdown = None
                    seq_buf.clear()

            seq_buf.append(feat)
            stat_top, stat_prob = "00_neutral", 1.0
            shut_prob = 0.0

            # ==================== BRAIN 2: DELIBERATE 1.0s SHUTDOWN ====================
            if len(seq_buf) == SEQ_LEN and status["num_hands"] == 2 and pending_shutdown is None:
                seq_2d = np.stack(seq_buf, axis=0).astype(np.float32)
                d_probs = softmax(dynamic_sess.run(None, {dynamic_in: seq_2d[None]})[0][0])
                shut_prob = float(d_probs[1])
                if shut_prob >= 0.92 and passes_shutdown_guard(seq_2d):
                    shut_streak += 1
                    if shut_streak >= 4 and (now - last_shut_fire >= 6.0):
                        pending_shutdown = (now + 5.0, now)
                        sfx.play("warn")
                        notify("SHUTDOWN in 5s!", "Raise BOTH hands after 1s to CANCEL", urgency="critical", timeout_ms=4800)
                        print("[WARNING] Shutdown triggered — 5s countdown")
                        suppress_static_until = now + 1.0
                        seq_buf.clear()
                        static_prob_buf.clear()
                        shut_streak = 0
                else:
                    shut_streak = 0
            else:
                shut_streak = 0

            # ==================== BRAIN 1: INSTANT 0.2s STATIC POSE ====================
            if status["num_hands"] > 0 and pending_shutdown is None and now >= suppress_static_until:
                wrist_speed = float(np.linalg.norm(feat[126:129]) + np.linalg.norm(feat[129:132]))
                if wrist_speed < 0.22:
                    s_feat = np.concatenate([feat[:126], feat[132:137]], axis=0).astype(np.float32)
                    s_probs = softmax(static_sess.run(None, {static_in: s_feat[None]})[0][0])
                    static_prob_buf.append(s_probs)

                    if len(static_prob_buf) == STATIC_VOTE_WINDOW:
                        mean_p = np.mean(static_prob_buf, axis=0)
                        scid = int(np.argmax(mean_p))
                        stat_top = STATIC_CLASSES[scid]
                        stat_prob = float(mean_p[scid])

                        if latched_toggle is not None:
                            if stat_top != latched_toggle or stat_prob < 0.65:
                                release_frames += 1
                                if release_frames >= 8:
                                    latched_toggle = None
                                    release_frames = 0
                            else:
                                release_frames = 0

                        if stat_top in TWO_HAND_STATIC:
                            valid_hands = (status["num_hands"] == 2)
                        elif stat_top in ONE_HAND_STATIC:
                            valid_hands = (status["num_hands"] == 1)
                        else:
                            valid_hands = True

                        if stat_top != "00_neutral" and valid_hands and stat_prob >= STATIC_THRESH[stat_top]:
                            if stat_top in HOLD_REPEAT_INTERVAL:
                                if now - last_static_fire.get(stat_top, 0.0) >= HOLD_REPEAT_INTERVAL[stat_top]:
                                    execute_static_action(stat_top, sfx, args.dry_run)
                                    last_static_fire[stat_top] = now
                                    last_banner = f"{stat_top} ({stat_prob*100:.0f}%)"
                                    banner_until = now + 1.2
                            else:
                                min_cd = 2.0 if stat_top == "19_transcript" else 0.8
                                if latched_toggle != stat_top and (now - last_static_fire.get(stat_top, 0.0) >= min_cd):
                                    execute_static_action(stat_top, sfx, args.dry_run)
                                    last_static_fire[stat_top] = now
                                    latched_toggle = stat_top
                                    release_frames = 0
                                    last_banner = f"{stat_top} ({stat_prob*100:.0f}%)"
                                    banner_until = now + 1.4
                else:
                    static_prob_buf.clear()

            if not args.no_window:
                draw_hands(frame, result)
                h, w = frame.shape[:2]
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, 84), (15, 23, 42), -1)
                cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
                cv2.putText(frame, "OMARCHY HAND GESTURES (CORE 11)", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"Pose: {stat_top} ({stat_prob*100:.0f}%) | Shutdown: {shut_prob*100:.0f}%", (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (56, 189, 248), 1, cv2.LINE_AA)
                msg = last_banner if now < banner_until else ""
                if pending_shutdown is not None:
                    rem = max(0.0, pending_shutdown[0] - now)
                    msg = f"SHUTDOWN IN {rem:.1f}s (BOTH HANDS TO CANCEL)"
                    cv2.rectangle(frame, (4, 4), (w - 4, h - 4), (0, 60, 255), 6)
                if msg:
                    cv2.putText(frame, msg, (14, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (74, 222, 128), 2, cv2.LINE_AA)
                cv2.imshow(win, frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        tracker.close()
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
