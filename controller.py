"""Omarchy Hand Gesture Controller — V4 Final:
  - Brain 1 (0.2s Instant Static Pose MLP):  13 static poses (including 2-hand Screenshot!)
  - Brain 2 (1.0s Deliberate Shutdown Net):  Both hands open -> close x2 (5s cancelable countdown)
  - Stroke Engine (One Euro + Monotonic):    Natural Left/Right/Up/Down sweeps & Two-Hand Zoom In/Out
  - Window Mode State Machine:               Zoom Out -> amber border + L/R/U/D window focus -> Zoom In maximizes
  - Black-box recorder (SIGUSR1 / `gestures oops`): dumps last 4s of raw landmarks for tuning
  - Direct Hyprland Unix IPC socket for <1ms workspace & window focus dispatch
"""

import argparse
import collections
import json
import math
import os
import shutil
import signal
import socket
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
from stroke_engine import StrokeConfig, StrokeEngine, raw_from_mediapipe

ROOT = Path(__file__).resolve().parent
LANDMARKER_PATH = ROOT / "models" / "hand_landmarker.task"
STATIC_ONNX = ROOT / "models" / "static_pose_v4.onnx"
DYNAMIC_ONNX = ROOT / "models" / "dynamic_motion_v4.onnx"
STROKE_CFG_PATH = ROOT / "stroke_config.json"
OOPS_DIR = ROOT / "data_raw" / "_oops"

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
    "25_screenshot",
]

SEQ_LEN = 30
STATIC_VOTE_WINDOW = 6  # ~0.20s at 30 FPS

STATIC_THRESH = {
    "03_lock": 0.92,
    "06_play_pause": 0.94,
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
    "25_screenshot": 0.90,
}

# Extra hold duration (seconds) before firing specific poses
EXTRA_HOLD_SEC = {
    "06_play_pause": 0.50,  # Open palm held STILL 0.5s -> Play/Pause; moving -> Sweep!
    "25_screenshot": 0.40,  # Hold camera frame 0.4s -> crisp deliberate screenshot
}

HOLD_REPEAT_INTERVAL = {
    "08_vol_up": 0.45,
    "09_vol_down": 0.45,
    "10_bri_up": 0.45,
    "11_bri_down": 0.45,
    "21_point_left": 0.65,
    "22_point_right": 0.65,
}

ONE_HAND_STATIC = {"08_vol_up", "09_vol_down"}
TWO_HAND_STATIC = {"03_lock", "10_bri_up", "11_bri_down", "25_screenshot"}


class HyprIPC:
    """Direct Unix socket client for Hyprland (~0.3ms, zero subprocess overhead)."""

    def __init__(self):
        self.sock_path = self._find_socket()

    @staticmethod
    def _find_socket() -> str | None:
        sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
        xdg = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        if sig:
            p = Path(xdg) / "hypr" / sig / ".socket.sock"
            if p.exists():
                return str(p)
        return None

    def send(self, command: str) -> str:
        if not self.sock_path or not Path(self.sock_path).exists():
            self.sock_path = self._find_socket()
        if self.sock_path:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(0.8)
                    s.connect(self.sock_path)
                    s.sendall(command.encode("utf-8"))
                    chunks = []
                    while True:
                        chunk = s.recv(8192)
                        if not chunk:
                            break
                        chunks.append(chunk)
                    return b"".join(chunks).decode("utf-8", errors="ignore")
            except Exception:
                pass
        # Fallback to hyprctl
        try:
            parts = command.split(" ", 1)
            return subprocess.check_output(["hyprctl", *parts], text=True, stderr=subprocess.DEVNULL, timeout=1.0)
        except Exception:
            return ""

    def dispatch(self, expr: str, dry_run: bool = False):
        if dry_run:
            print(f"[DRY-RUN] hypr dispatch {expr}")
            return
        print(f"[EXEC] hypr dispatch {expr}")
        self.send(f"dispatch {expr}")

    def set_active_border(self, rgba_str: str, dry_run: bool = False):
        if dry_run:
            return
        self.send(f'eval hl.config({{ general = {{ col = {{ active_border = "{rgba_str}" }} }} }})')

    def get_active_border(self) -> str:
        """Read current active_border gradient/color and convert ARGB hex to rgba(RRGGBBAA)."""
        try:
            opt = self.json_query("getoption general:col.active_border")
            grad = opt.get("gradient", "")
            tok = grad.split()[0] if grad else ""
            if len(tok) == 8:
                # Hyprland reports ARGB hex (e.g. ff7fbbb3) -> rgba(7fbbb3ff)
                aa, rrggbb = tok[:2], tok[2:]
                return f"rgba({rrggbb}{aa})"
        except Exception:
            pass
        return "rgba(7fbbb3ff)"

    def json_query(self, req: str) -> dict:
        try:
            return json.loads(self.send(f"j/{req}"))
        except Exception:
            return {}


class AudioFeedback:
    """Distinct subtle tones: click, rising Window Mode, falling exit, soft edge bump, shutter, warn."""

    def __init__(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="omarchy_gestures_sfx_"))
        self.click = self._make_tones("click.wav", [(920, 0.038, 0.18)])
        self.mode_on = self._make_tones("mode_on.wav", [(600, 0.055, 0.20), (880, 0.075, 0.22)])
        self.mode_off = self._make_tones("mode_off.wav", [(820, 0.055, 0.20), (540, 0.075, 0.20)])
        self.bump = self._make_tones("bump.wav", [(220, 0.065, 0.22)])
        self.shutter = self._make_tones("shutter.wav", [(1400, 0.025, 0.22), (700, 0.035, 0.18)])
        self.warn = self._make_tones("warn.wav", [(440, 0.140, 0.28)])

    def _make_tones(self, name: str, notes: list[tuple[float, float, float]]) -> Path:
        p = self.tmpdir / name
        sr = 22050
        buf = bytearray()
        for freq, dur, vol in notes:
            n = int(sr * dur)
            for i in range(n):
                env = min(1.0, i / 120.0, (n - i) / 260.0)
                val = int(32767 * vol * env * math.sin(2 * math.pi * freq * i / sr))
                buf += struct.pack("<h", val)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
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
        out = subprocess.check_output(["busctl", "--user", "list", "--no-legend"], text=True, stderr=subprocess.DEVNULL, timeout=1.5)
        players = [line.split()[0] for line in out.splitlines() if line.strip().startswith("org.mpris.MediaPlayer2.")]
        if not players:
            notify("Play / Pause", "No active media player found", timeout_ms=1200)
            return
        target = players[0]
        for p in players:
            try:
                st = subprocess.check_output(
                    ["busctl", "--user", "get-property", p, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player", "PlaybackStatus"],
                    text=True, stderr=subprocess.DEVNULL, timeout=0.5,
                )
                if "Playing" in st:
                    target = p
                    break
            except Exception:
                pass
        print(f"[EXEC] MPRIS PlayPause -> {target}")
        subprocess.Popen(
            ["busctl", "--user", "call", target, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player", "PlayPause"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"[ERROR] MPRIS PlayPause failed: {e}")


class NavigationController:
    """
    Workspace Mode <-> Window Mode state machine:
      - Workspace Mode (default):
          SWEEP_LEFT / 👈   -> Workspace N-1 (3 -> 2 -> 1)
          SWEEP_RIGHT / 👉  -> Workspace N+1 (1 -> 2 -> 3)
          SWEEP_UP / DOWN   -> Ignored (safe!)
          ZOOM_OUT          -> Enter Window Mode (un-maximize, amber border, rising tone)
      - Window Mode (auto-exits after 10s idle):
          SWEEP_LEFT/RIGHT/UP/DOWN (or 👈/👉) -> Directional focus l/r/u/d (with cycle_next fallback)
          ZOOM_IN           -> Maximize focused window, restore border, falling tone, back to Workspace Mode
    """

    WINDOW_MODE_TIMEOUT = 10.0
    DEFAULT_BORDER = "rgba(7fbbb3ff)"
    WINDOW_MODE_BORDER = "rgba(f59e0bee)"

    def __init__(self, hypr: HyprIPC, sfx: AudioFeedback, dry_run: bool = False):
        self.hypr = hypr
        self.sfx = sfx
        self.dry_run = dry_run
        self.window_mode = False
        self.last_win_activity = 0.0
        self.saved_border = self.DEFAULT_BORDER

    def tick(self, now: float):
        if self.window_mode and (now - self.last_win_activity >= self.WINDOW_MODE_TIMEOUT):
            self._exit_window_mode(maximize=False, reason="timeout")

    def _enter_window_mode(self, now: float):
        self.saved_border = self.hypr.get_active_border()
        aw = self.hypr.json_query("activewindow")
        if int(aw.get("fullscreen", 0)) != 0:
            self.hypr.dispatch('hl.dsp.window.fullscreen({ mode = "maximized" })', self.dry_run)
        self.window_mode = True
        self.last_win_activity = now
        self.hypr.set_active_border(self.WINDOW_MODE_BORDER, self.dry_run)
        self.sfx.play("mode_on")
        notify("Window Mode", "Sweep L / R / U / D to pick window · Pull Apart to Zoom In", timeout_ms=2200)
        print("[MODE] Entered WINDOW MODE (amber border)")

    def _exit_window_mode(self, maximize: bool, reason: str = "zoom_in"):
        self.window_mode = False
        self.hypr.set_active_border(self.saved_border, self.dry_run)
        if maximize:
            aw = self.hypr.json_query("activewindow")
            if int(aw.get("fullscreen", 0)) == 0:
                self.hypr.dispatch('hl.dsp.window.fullscreen({ mode = "maximized" })', self.dry_run)
            title = aw.get("class") or aw.get("title", "")[:32]
            self.sfx.play("mode_off")
            notify("Zoomed In (Workspace Mode)", title or "Window Maximized", timeout_ms=1300)
            print(f"[MODE] Exited WINDOW MODE -> Maximized ({title})")
        else:
            self.sfx.play("mode_off")
            notify("Workspace Mode", "Window Mode timed out", timeout_ms=1100)
            print(f"[MODE] Exited WINDOW MODE ({reason})")

    def _focus_window_dir(self, direction: str, now: float):
        self.last_win_activity = now
        before = self.hypr.json_query("activewindow").get("address", "")
        self.hypr.dispatch(f'hl.dsp.focus({{ direction = "{direction}" }})', self.dry_run)
        if not self.dry_run:
            time.sleep(0.04)
            after_w = self.hypr.json_query("activewindow")
            if after_w.get("address", "") == before:
                # Fallback to cycle_next for scrolling/single-axis layouts when directional move hits edge
                if direction in ("l", "u"):
                    self.hypr.dispatch("hl.dsp.window.cycle_next({ next = false })", self.dry_run)
                else:
                    self.hypr.dispatch("hl.dsp.window.cycle_next()", self.dry_run)
                self.hypr.dispatch("hl.dsp.window.bring_to_top()", self.dry_run)
                time.sleep(0.04)
                after_w = self.hypr.json_query("activewindow")
            if after_w.get("address", "") == before:
                self.sfx.play("bump")
            else:
                self.sfx.play("click")
                cls = after_w.get("class", "")
                if cls:
                    notify(f"Window ({direction.upper()})", cls, timeout_ms=800)

    def _step_workspace(self, delta: int):
        cur = int(self.hypr.json_query("activeworkspace").get("id", 1))
        target = max(1, min(10, cur + delta))
        if target == cur:
            self.sfx.play("bump")
            notify(f"Workspace {cur}", "At edge", timeout_ms=800)
            return
        self.sfx.play("click")
        self.hypr.dispatch(f'hl.dsp.focus({{ workspace = "{target}" }})', self.dry_run)
        notify(f"Workspace {target}", f"{cur} -> {target}", timeout_ms=850)

    def handle_stroke(self, event: str, now: float):
        if event == "ZOOM_OUT":
            if not self.window_mode:
                self._enter_window_mode(now)
            else:
                self.last_win_activity = now
                self.sfx.play("bump")
        elif event == "ZOOM_IN":
            if self.window_mode:
                self._exit_window_mode(maximize=True)
            else:
                aw = self.hypr.json_query("activewindow")
                if int(aw.get("fullscreen", 0)) == 0:
                    self.hypr.dispatch('hl.dsp.window.fullscreen({ mode = "maximized" })', self.dry_run)
                    self.sfx.play("mode_off")
                    notify("Maximized", aw.get("class", ""), timeout_ms=1000)
                else:
                    self.sfx.play("bump")
        elif event == "SWEEP_LEFT":
            if self.window_mode:
                self._focus_window_dir("l", now)
            else:
                self._step_workspace(-1)
        elif event == "SWEEP_RIGHT":
            if self.window_mode:
                self._focus_window_dir("r", now)
            else:
                self._step_workspace(+1)
        elif event == "SWEEP_UP":
            if self.window_mode:
                self._focus_window_dir("u", now)
        elif event == "SWEEP_DOWN":
            if self.window_mode:
                self._focus_window_dir("d", now)

    def force_restore_border(self):
        if self.window_mode:
            self.hypr.set_active_border(self.saved_border, self.dry_run)
            self.window_mode = False


def passes_shutdown_guard(seq_arr: np.ndarray) -> bool:
    has_l = seq_arr[:, 135] > 0.5
    has_r = seq_arr[:, 136] > 0.5
    both_ratio = float(np.mean(has_l & has_r))
    tip_cols_l = [i * 3 + c for i in (8, 12, 16, 20) for c in (0, 1)]
    tip_cols_r = [63 + i * 3 + c for i in (8, 12, 16, 20) for c in (0, 1)]
    motion_l = float(np.std(seq_arr[has_l][:, tip_cols_l])) if np.sum(has_l) > 4 else 0.0
    motion_r = float(np.std(seq_arr[has_r][:, tip_cols_r])) if np.sum(has_r) > 4 else 0.0
    return both_ratio >= 0.55 and motion_l >= 0.14 and motion_r >= 0.14


def execute_static_action(cls_name: str, nav: NavigationController, sfx: AudioFeedback, now: float, dry_run: bool):
    if cls_name == "03_lock":
        nav.force_restore_border()
        sfx.play("mode_off")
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
        nav.force_restore_border()
        sfx.play("mode_on")
        run_cmd(["omarchy-launch-or-focus", "^antigravity$", "antigravity"], dry_run)
        notify("AI Agent", "Focused Antigravity", timeout_ms=1000)
    elif cls_name == "19_transcript":
        sfx.play("mode_on")
        run_cmd(["omarchy-dictation", "toggle"], dry_run)
        notify("Voice Transcript", "Toggled Dictation", timeout_ms=1100)
    elif cls_name == "20_enter_submit":
        sfx.play("click")
        run_cmd(["wtype", "-k", "Return"], dry_run)
        notify("Submit", "Pressed Enter", timeout_ms=850)
    elif cls_name == "21_point_left":
        nav.handle_stroke("SWEEP_LEFT", now)
    elif cls_name == "22_point_right":
        nav.handle_stroke("SWEEP_RIGHT", now)
    elif cls_name == "25_screenshot":
        sfx.play("shutter")
        run_cmd(["omarchy", "capture", "screenshot", "fullscreen", "save", "copy"], dry_run)


def main():
    parser = argparse.ArgumentParser(description="Omarchy V4 Final Gesture Controller")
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
    hypr = HyprIPC()
    nav = NavigationController(hypr, sfx, dry_run=args.dry_run)
    stroke_cfg = StrokeConfig.load(STROKE_CFG_PATH)
    stroke_eng = StrokeEngine(stroke_cfg)

    # Black-box rolling 4-second ring buffer (dumped on SIGUSR1 via `gestures oops`)
    blackbox_raw = collections.deque(maxlen=120)
    blackbox_ts = collections.deque(maxlen=120)
    oops_requested = [False]

    def _on_sigusr1(_signum, _frame):
        oops_requested[0] = True

    signal.signal(signal.SIGUSR1, _on_sigusr1)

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

    win = "Omarchy Gestures V4 [Debug HUD]"
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 900, 660)

    seq_buf = collections.deque(maxlen=SEQ_LEN)
    static_prob_buf = collections.deque(maxlen=STATIC_VOTE_WINDOW)

    latched_toggle = None
    release_frames = 0
    hold_cls = None
    hold_t0 = 0.0
    last_static_fire: dict[str, float] = {}

    shut_streak = 0
    last_shut_fire = 0.0
    pending_shutdown = None
    suppress_static_until = 0.0

    last_hand_seen = time.monotonic()
    read_failures = 0
    last_banner = "V4 Final Ready (Strokes + Window Mode + Core 14)"
    banner_until = time.monotonic() + 3.0

    notify("Omarchy Gestures V4 Active", "Natural Sweeps + Window Mode + Screenshot", timeout_ms=2000)
    print(f"Omarchy Gesture Controller V4 Final started | dry_run={args.dry_run} | enable_power={args.enable_power} | headless={args.no_window}")

    try:
        while True:
            if oops_requested[0]:
                oops_requested[0] = False
                if len(blackbox_raw) > 5:
                    OOPS_DIR.mkdir(parents=True, exist_ok=True)
                    out_p = OOPS_DIR / f"oops_{int(time.time())}.npz"
                    np.savez_compressed(
                        out_p,
                        raw=np.stack(list(blackbox_raw), axis=0).astype(np.float32),
                        ts=np.array(list(blackbox_ts), dtype=np.float64),
                    )
                    sfx.play("shutter")
                    notify("Black-Box Saved", out_p.name, timeout_ms=1600)
                    print(f"[OOPS] Saved last {len(blackbox_raw)} frames -> {out_p}")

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
                    stroke_eng.reset()
                    time.sleep(2.0)
                    cap = open_cam()
                else:
                    time.sleep(0.04)
                continue
            read_failures = 0
            frame = cv2.flip(frame, 1)
            feat, result, status = tracker.process(frame)
            raw_pts = raw_from_mediapipe(result)
            now = time.monotonic()

            blackbox_raw.append(raw_pts)
            blackbox_ts.append(now)
            nav.tick(now)

            if status["num_hands"] > 0:
                last_hand_seen = now
            else:
                static_prob_buf.clear()
                latched_toggle = None
                release_frames = 0
                hold_cls = None
                if args.no_window and pending_shutdown is None and not nav.window_mode and (now - last_hand_seen > 4.0):
                    time.sleep(0.03)

            # Pending Shutdown countdown
            if pending_shutdown is not None:
                fire_at, started_at = pending_shutdown
                rem = fire_at - now
                if (now - started_at) >= 1.0 and result.hand_landmarks and len(result.hand_landmarks) == 2:
                    pending_shutdown = None
                    sfx.play("mode_off")
                    notify("Shutdown Cancelled", "", timeout_ms=1800)
                    print("[CANCELLED] 01_shutdown")
                    seq_buf.clear()
                    static_prob_buf.clear()
                    suppress_static_until = now + 1.0
                    continue
                if rem <= 0:
                    nav.force_restore_border()
                    if args.enable_power:
                        run_cmd(["omarchy", "system", "shutdown"], args.dry_run)
                    else:
                        notify("Shutdown (Safe Mode)", "Pass --enable-power")
                    last_shut_fire = now
                    pending_shutdown = None
                    seq_buf.clear()

            # ==================== 1. STROKE & TWO-HAND ZOOM ENGINE ====================
            # Mode-aware gating:
            #   - Workspace Mode: allow ZOOM_OUT (push together) + H sweeps; ignore V lifts & ZOOM_IN setup
            #   - Window Mode:    allow ZOOM_IN (pull apart) + H & V sweeps
            stroke_ev, stroke_dbg = stroke_eng.update(
                raw_pts,
                now,
                allow_zoom_out=not nav.window_mode,
                allow_zoom_in=nav.window_mode,
                allow_vertical=nav.window_mode,
            )
            if stroke_ev is not None and pending_shutdown is None:
                print(f"[STROKE] {stroke_ev} (mode={'WINDOW' if nav.window_mode else 'WORKSPACE'})")
                nav.handle_stroke(stroke_ev, now)
                last_banner = f"STROKE: {stroke_ev}"
                banner_until = now + 1.6
                suppress_static_until = now + 0.45
                static_prob_buf.clear()
                hold_cls = None

            seq_buf.append(feat)
            stat_top, stat_prob = "00_neutral", 1.0
            shut_prob = 0.0

            # ==================== 2. DELIBERATE 1.0s SHUTDOWN BRAIN ====================
            if len(seq_buf) == SEQ_LEN and status["num_hands"] == 2 and pending_shutdown is None and not stroke_dbg["zoom_active"]:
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

            # ==================== 3. INSTANT 0.2s STATIC POSE BRAIN ====================
            # Yields immediately when StrokeEngine sees active hand travel (Play/Pause vs Sweep!)
            if status["num_hands"] > 0 and pending_shutdown is None and now >= suppress_static_until and not stroke_eng.is_moving():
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
                        # Extra steady-hold gate for Play/Pause (0.5s) and Screenshot (0.4s)
                        req_hold = EXTRA_HOLD_SEC.get(stat_top, 0.0)
                        if req_hold > 0.0:
                            if hold_cls != stat_top:
                                hold_cls = stat_top
                                hold_t0 = now
                            if (now - hold_t0) < req_hold:
                                pass  # Still holding steady
                            else:
                                min_cd = 2.0 if stat_top == "25_screenshot" else 1.0
                                if latched_toggle != stat_top and (now - last_static_fire.get(stat_top, 0.0) >= min_cd):
                                    execute_static_action(stat_top, nav, sfx, now, args.dry_run)
                                    last_static_fire[stat_top] = now
                                    latched_toggle = stat_top
                                    release_frames = 0
                                    hold_cls = None
                                    last_banner = f"{stat_top} ({stat_prob*100:.0f}%)"
                                    banner_until = now + 1.4
                        elif stat_top in HOLD_REPEAT_INTERVAL:
                            hold_cls = None
                            if now - last_static_fire.get(stat_top, 0.0) >= HOLD_REPEAT_INTERVAL[stat_top]:
                                execute_static_action(stat_top, nav, sfx, now, args.dry_run)
                                last_static_fire[stat_top] = now
                                last_banner = f"{stat_top} ({stat_prob*100:.0f}%)"
                                banner_until = now + 1.2
                        else:
                            hold_cls = None
                            min_cd = 2.0 if stat_top == "19_transcript" else 0.8
                            if latched_toggle != stat_top and (now - last_static_fire.get(stat_top, 0.0) >= min_cd):
                                execute_static_action(stat_top, nav, sfx, now, args.dry_run)
                                last_static_fire[stat_top] = now
                                latched_toggle = stat_top
                                release_frames = 0
                                last_banner = f"{stat_top} ({stat_prob*100:.0f}%)"
                                banner_until = now + 1.4
                    else:
                        hold_cls = None
            else:
                if stroke_eng.is_moving():
                    static_prob_buf.clear()
                    hold_cls = None

            if not args.no_window:
                draw_hands(frame, result)
                h, w = frame.shape[:2]
                # Draw live hand motion trails (cyan = phys Right, amber = phys Left)
                trail_colors = [(255, 220, 40), (40, 190, 255)]
                for s_idx, trail in enumerate(stroke_dbg["trails"]):
                    if len(trail) >= 2:
                        pts = [(int(px * w), int(py * h)) for px, py in trail]
                        for a, b in zip(pts, pts[1:]):
                            cv2.line(frame, a, b, trail_colors[s_idx], 3, cv2.LINE_AA)

                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, 102), (15, 23, 42), -1)
                cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

                mode_lbl = "WINDOW MODE" if nav.window_mode else "WORKSPACE MODE"
                mode_col = (0, 190, 255) if nav.window_mode else (74, 222, 128)
                cv2.putText(frame, f"OMARCHY V4 | {mode_lbl}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, mode_col, 2, cv2.LINE_AA)
                spd_r, spd_l = stroke_dbg["speeds"][0], stroke_dbg["speeds"][1]
                cv2.putText(frame, f"Pose: {stat_top} ({stat_prob*100:.0f}%) | Speed L:{spd_l:.1f} R:{spd_r:.1f} p/s", (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (203, 213, 225), 1, cv2.LINE_AA)
                if stroke_dbg["reject"]:
                    cv2.putText(frame, f"Stroke reject: {stroke_dbg['reject']}", (14, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 160, 255), 1, cv2.LINE_AA)

                msg = last_banner if now < banner_until else ""
                if pending_shutdown is not None:
                    rem = max(0.0, pending_shutdown[0] - now)
                    msg = f"SHUTDOWN IN {rem:.1f}s (BOTH HANDS TO CANCEL)"
                    cv2.rectangle(frame, (4, 4), (w - 4, h - 4), (0, 60, 255), 6)
                elif nav.window_mode:
                    cv2.rectangle(frame, (4, 4), (w - 4, h - 4), (0, 180, 255), 4)
                if msg:
                    cv2.putText(frame, msg, (14, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (74, 222, 128), 2, cv2.LINE_AA)

                cv2.imshow(win, frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        nav.force_restore_border()
        tracker.close()
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
