"""Rule-based Stroke & Two-Hand Zoom Engine with One Euro Filtering, Monotonic Segmentation, and Telemetry.

Note on MediaPipe handedness with cv2.flip(frame, 1) (mirrored webcam):
  - MediaPipe assumes an un-mirrored image, so on a mirrored frame:
      slot 0 (MediaPipe "Left")  = user's PHYSICAL RIGHT HAND (right side of mirrored screen)
      slot 1 (MediaPipe "Right") = user's PHYSICAL LEFT HAND  (left side of mirrored screen)
  We expose physical_hand = "R" for slot 0 and "L" for slot 1!

Detected events:
  - SWEEP_LEFT  : Physical LEFT hand sweeping Right -> Left (dx < 0)
  - SWEEP_RIGHT : Physical RIGHT hand sweeping Left -> Right (dx > 0)
  - SWEEP_UP    : Either hand sweeping Up (dy < 0)
  - SWEEP_DOWN  : Either hand sweeping Down (dy > 0)
  - ZOOM_OUT    : Both hands pushing symmetrically TOGETHER
  - ZOOM_IN     : Both hands pulling symmetrically APART
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
from pathlib import Path

import numpy as np


class OneEuroFilter1D:
    def __init__(self, min_cutoff: float = 1.8, beta: float = 0.08, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: float | None = None
        self.dx_prev: float = 0.0
        self.t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def update(self, x: float, t: float) -> tuple[float, float]:
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            self.dx_prev = 0.0
            return x, 0.0
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat, dx_hat


class OneEuroFilter2D:
    def __init__(self, min_cutoff: float = 1.8, beta: float = 0.08):
        self.fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)
        self.fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def update(self, x: float, y: float, t: float) -> tuple[float, float, float, float]:
        xh, vx = self.fx.update(x, t)
        yh, vy = self.fy.update(y, t)
        return xh, yh, vx, vy


@dataclasses.dataclass
class StrokeConfig:
    start_speed: float = 1.6        # palm-units / s to start a monotonic stroke
    end_speed: float = 0.7          # palm-units / s to terminate
    end_frames: int = 2
    min_duration: float = 0.08
    max_duration: float = 0.95
    min_travel_h: float = 1.25      # palm units for horizontal sweep
    min_travel_v: float = 1.35      # palm units for vertical sweep (rejects desk fidgets)
    min_peak_speed: float = 2.4     # palm-units / s
    min_straightness: float = 0.72  # net_disp / path_len
    min_axis_ratio: float = 1.60    # dominant / secondary axis
    min_open_ratio: float = 0.30    # works even when hand tilts edge-on during sweep
    max_palm_y: float = 0.90        # ignore hands resting below desk edge
    global_refractory: float = 0.40
    opposite_refractory: float = 0.95
    # Two-hand Zoom thresholds
    zoom_in_ratio: float = 1.45
    zoom_out_ratio: float = 0.68
    zoom_min_delta: float = 0.85    # min change in inter-palm distance (palm units)
    zoom_min_sym_speed: float = 0.45
    zoom_refractory: float = 0.95

    @classmethod
    def load(cls, path: Path) -> "StrokeConfig":
        if path.exists():
            data = json.loads(path.read_text())
            valid = {f.name for f in dataclasses.fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in valid})
        return cls()

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2))


OPPOSITE = {
    "SWEEP_LEFT": "SWEEP_RIGHT",
    "SWEEP_RIGHT": "SWEEP_LEFT",
    "SWEEP_UP": "SWEEP_DOWN",
    "SWEEP_DOWN": "SWEEP_UP",
    "ZOOM_IN": "ZOOM_OUT",
    "ZOOM_OUT": "ZOOM_IN",
}


def palm_metrics(pts21: np.ndarray) -> tuple[float, float, float, bool]:
    """From (21, 3) raw image-space landmarks return (cx, cy, palm_size, is_open_hand).
    Open-hand check works both flat facing camera AND tilted sideways (karate-chop sweep)!
    """
    palm_pts = pts21[[0, 5, 9, 13, 17], :2]
    cx = float(np.mean(palm_pts[:, 0]))
    cy = float(np.mean(palm_pts[:, 1]))
    palm_size = float(np.linalg.norm(pts21[9, :2] - pts21[0, :2]))
    palm_size = max(palm_size, 0.035)

    wrist = pts21[0, :2]
    extended = 0
    tip_ratios = []
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        d_tip = float(np.linalg.norm(pts21[tip, :2] - wrist))
        d_pip = float(np.linalg.norm(pts21[pip, :2] - wrist))
        tip_ratios.append(d_tip / palm_size)
        if d_tip > d_pip * 1.05:
            extended += 1
    # Open hand if >=3 fingers extended OR average fingertip reach clearly open (not a fist)
    is_open = (extended >= 3) or (float(np.mean(tip_ratios)) >= 1.45)
    return cx, cy, palm_size, is_open


def raw_from_mediapipe(result) -> np.ndarray:
    """Extract (2, 21, 3) image-space landmarks (slot 0 = MP 'Left' / phys Right, slot 1 = MP 'Right' / phys Left)."""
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


@dataclasses.dataclass
class HandSlotState:
    filt: OneEuroFilter2D = dataclasses.field(default_factory=OneEuroFilter2D)
    palm_ema: float | None = None
    missing_frames: int = 0
    # Monotonic active stroke
    active: bool = False
    axis: str | None = None      # "H" or "V" locked once motion begins
    sign: int = 0                # -1 or +1 along locked axis
    slow_frames: int = 0
    samples: list = dataclasses.field(default_factory=list)  # (t, x, y, palm, is_open)
    peak_speed: float = 0.0
    trail: collections.deque = dataclasses.field(default_factory=lambda: collections.deque(maxlen=28))
    last_speed: float = 0.0
    last_pos: tuple[float, float] | None = None
    last_open: bool = False


class StrokeEngine:
    """Monotonic-segment Stroke & Two-Hand Symmetric Zoom Engine."""

    def __init__(self, cfg: StrokeConfig | None = None):
        self.cfg = cfg or StrokeConfig()
        # Note: on mirrored webcam frame: slot 0 = physical RIGHT hand, slot 1 = physical LEFT hand
        self.slots = [HandSlotState(), HandSlotState()]
        self.last_event_time = -10.0
        self.last_event_name: str | None = None
        self.last_by_type: dict[str, float] = {}
        self.last_reject_reason: str = ""
        self.last_reject_until: float = 0.0

        # Two-hand Zoom episode state
        self.zoom_active = False
        self.zoom_dir: str | None = None
        self.zoom_t0 = 0.0
        self.zoom_d0 = 0.0
        self.zoom_slow_frames = 0
        self.zoom_d_filt = OneEuroFilter1D(min_cutoff=2.0, beta=0.05)

    def reset(self):
        for s in self.slots:
            s.filt.reset()
            s.palm_ema = None
            s.missing_frames = 0
            self._clear_stroke(s)
            s.trail.clear()
            s.last_speed = 0.0
            s.last_pos = None
            s.last_open = False
        self._reset_zoom()

    @staticmethod
    def _clear_stroke(st: HandSlotState):
        st.active = False
        st.axis = None
        st.sign = 0
        st.slow_frames = 0
        st.samples = []
        st.peak_speed = 0.0

    def _reset_zoom(self):
        self.zoom_active = False
        self.zoom_dir = None
        self.zoom_slow_frames = 0
        self.zoom_d_filt.reset()

    def _set_reject(self, reason: str, t: float):
        self.last_reject_reason = reason
        self.last_reject_until = t + 1.8

    def _can_fire(self, event: str, t: float) -> tuple[bool, str]:
        if t - self.last_event_time < self.cfg.global_refractory:
            return False, "cooldown"
        opp = OPPOSITE.get(event)
        if opp and (t - self.last_by_type.get(opp, -10.0) < self.cfg.opposite_refractory):
            return False, f"return-block({opp})"
        if event in ("ZOOM_IN", "ZOOM_OUT") and (t - self.last_by_type.get(event, -10.0) < self.cfg.zoom_refractory):
            return False, "zoom-cooldown"
        return True, ""

    def _record_fire(self, event: str, t: float):
        self.last_event_time = t
        self.last_event_name = event
        self.last_by_type[event] = t
        self.last_reject_reason = ""

    def is_moving(self) -> bool:
        if self.zoom_active:
            return True
        return any(s.active or s.last_speed >= self.cfg.start_speed * 0.85 for s in self.slots)

    def update(self, raw_2x21x3: np.ndarray, t: float) -> tuple[str | None, dict]:
        present = []
        frame_info = [None, None]

        for idx in (0, 1):
            st = self.slots[idx]
            pts = raw_2x21x3[idx]
            if np.isnan(pts[0, 0]):
                st.missing_frames += 1
                st.last_speed = 0.0
                if st.missing_frames >= 3:
                    ev = self._evaluate_stroke(idx, t, final=True) if st.active else None
                    st.filt.reset()
                    st.palm_ema = None
                    st.trail.clear()
                    st.last_pos = None
                    if ev is not None:
                        return ev, self._debug_state(t)
                continue

            st.missing_frames = 0
            cx, cy, palm, is_open = palm_metrics(pts)
            st.palm_ema = palm if st.palm_ema is None else (0.25 * palm + 0.75 * st.palm_ema)
            xh, yh, vx, vy = st.filt.update(cx, cy, t)
            vx_p = vx / st.palm_ema
            vy_p = vy / st.palm_ema
            speed_p = math.hypot(vx_p, vy_p)

            st.last_speed = speed_p
            st.last_pos = (xh, yh)
            st.last_open = is_open
            st.trail.append((xh, yh))
            present.append(idx)
            frame_info[idx] = (xh, yh, vx_p, vy_p, speed_p, st.palm_ema, is_open)

        # ==================== 1. TWO-HAND SYMMETRIC ZOOM ====================
        if len(present) == 2:
            for idx in (0, 1):
                self._clear_stroke(self.slots[idx])

            lx, ly, lvx, _, _, l_palm, l_open = frame_info[0]
            rx, ry, rvx, _, _, r_palm, r_open = frame_info[1]
            avg_palm = max(0.5 * (l_palm + r_palm), 0.04)

            raw_dist = abs(rx - lx) / avg_palm
            dist_hat, d_vel = self.zoom_d_filt.update(raw_dist, t)

            # Determine which hand is physically on the left side of the mirrored screen
            left_vx = lvx if lx < rx else rvx
            right_vx = rvx if lx < rx else lvx
            sym_out = (left_vx < -self.cfg.zoom_min_sym_speed) and (right_vx > self.cfg.zoom_min_sym_speed)
            sym_in = (left_vx > self.cfg.zoom_min_sym_speed) and (right_vx < -self.cfg.zoom_min_sym_speed)

            if not self.zoom_active:
                if (l_open and r_open) and ly < self.cfg.max_palm_y and ry < self.cfg.max_palm_y:
                    if sym_out and d_vel > 1.0:
                        self.zoom_active = True
                        self.zoom_dir = "IN"
                        self.zoom_t0 = t
                        self.zoom_d0 = max(dist_hat, 0.35)
                        self.zoom_slow_frames = 0
                    elif sym_in and d_vel < -1.0 and dist_hat >= 1.2:
                        self.zoom_active = True
                        self.zoom_dir = "OUT"
                        self.zoom_t0 = t
                        self.zoom_d0 = max(dist_hat, 0.5)
                        self.zoom_slow_frames = 0
            else:
                dt = t - self.zoom_t0
                ratio = dist_hat / max(self.zoom_d0, 0.35)
                delta = dist_hat - self.zoom_d0

                if self.zoom_dir == "IN" and ratio >= self.cfg.zoom_in_ratio and delta >= self.cfg.zoom_min_delta and dt >= 0.10:
                    ok_fire, why = self._can_fire("ZOOM_IN", t)
                    self._reset_zoom()
                    if ok_fire:
                        self._record_fire("ZOOM_IN", t)
                        return "ZOOM_IN", self._debug_state(t)
                    self._set_reject(f"ZOOM_IN:{why}", t)
                elif self.zoom_dir == "OUT" and ratio <= self.cfg.zoom_out_ratio and (-delta) >= self.cfg.zoom_min_delta and dt >= 0.10:
                    ok_fire, why = self._can_fire("ZOOM_OUT", t)
                    self._reset_zoom()
                    if ok_fire:
                        self._record_fire("ZOOM_OUT", t)
                        return "ZOOM_OUT", self._debug_state(t)
                    self._set_reject(f"ZOOM_OUT:{why}", t)
                elif dt > 0.95:
                    self._set_reject(f"zoom-timeout(r={ratio:.2f},d={delta:+.2f})", t)
                    self._reset_zoom()
                else:
                    if abs(d_vel) < 0.45:
                        self.zoom_slow_frames += 1
                        if self.zoom_slow_frames >= 4:
                            self._set_reject(f"zoom-short(r={ratio:.2f},d={delta:+.2f})", t)
                            self._reset_zoom()
                    else:
                        self.zoom_slow_frames = 0

            return None, self._debug_state(t)

        if self.zoom_active:
            self._reset_zoom()

        # ==================== 2. ONE-HAND MONOTONIC STROKES ====================
        if len(present) == 1:
            idx = present[0]
            st = self.slots[idx]
            xh, yh, vx_p, vy_p, speed_p, palm, is_open = frame_info[idx]

            if not st.active:
                if speed_p >= self.cfg.start_speed and yh < self.cfg.max_palm_y:
                    st.active = True
                    st.axis = "H" if abs(vx_p) >= abs(vy_p) else "V"
                    st.sign = (-1 if vx_p < 0 else 1) if st.axis == "H" else (-1 if vy_p < 0 else 1)
                    st.slow_frames = 0
                    st.peak_speed = speed_p
                    st.samples = [(t, xh, yh, palm, is_open)]
            else:
                axis_v = vx_p if st.axis == "H" else vy_p
                reversed_dir = (axis_v * st.sign) < -0.5

                # If user reversed direction (starting return stroke), evaluate the peak segment BEFORE adding return!
                if reversed_dir:
                    ev = self._evaluate_stroke(idx, t, final=True)
                    if ev is not None:
                        return ev, self._debug_state(t)
                    # Start fresh monotonic segment in the new direction if fast enough
                    if speed_p >= self.cfg.start_speed and yh < self.cfg.max_palm_y:
                        st.active = True
                        st.axis = "H" if abs(vx_p) >= abs(vy_p) else "V"
                        st.sign = (-1 if vx_p < 0 else 1) if st.axis == "H" else (-1 if vy_p < 0 else 1)
                        st.peak_speed = speed_p
                        st.samples = [(t, xh, yh, palm, is_open)]
                    return None, self._debug_state(t)

                st.samples.append((t, xh, yh, palm, is_open))
                st.peak_speed = max(st.peak_speed, speed_p)
                dt = t - st.samples[0][0]

                # Instant mid-stroke fire once monotonic travel + straightness + open palm cleanly pass!
                ev = self._evaluate_stroke(idx, t, final=False)
                if ev is not None:
                    return ev, self._debug_state(t)

                if speed_p < self.cfg.end_speed:
                    st.slow_frames += 1
                else:
                    st.slow_frames = 0

                if st.slow_frames >= self.cfg.end_frames or dt >= self.cfg.max_duration:
                    ev = self._evaluate_stroke(idx, t, final=True)
                    if ev is not None:
                        return ev, self._debug_state(t)

        return None, self._debug_state(t)

    def _evaluate_stroke(self, idx: int, t: float, final: bool) -> str | None:
        st = self.slots[idx]
        samples = st.samples
        peak_speed = st.peak_speed

        def reject(msg: str):
            if final:
                self._clear_stroke(st)
                self._set_reject(msg, t)
            return None

        if len(samples) < 4:
            return reject("too-few-frames")

        t0, x0, y0, _, _ = samples[0]
        t1, x1, y1, _, _ = samples[-1]
        dur = t1 - t0
        if dur < self.cfg.min_duration:
            return reject(f"too-fast({dur:.2f}s)")
        if dur > self.cfg.max_duration:
            return reject(f"bad-dur({dur:.2f}s)")

        med_palm = max(float(np.median([s[3] for s in samples])), 0.04)
        dx = (x1 - x0) / med_palm
        dy = (y1 - y0) / med_palm
        net_disp = math.hypot(dx, dy)

        path_len = 0.0
        for a, b in zip(samples, samples[1:]):
            path_len += math.hypot(b[1] - a[1], b[2] - a[2]) / med_palm
        straightness = net_disp / max(path_len, 1e-4)
        open_ratio = sum(1 for s in samples if s[4]) / float(len(samples))

        if peak_speed < self.cfg.min_peak_speed:
            return reject(f"slow(pk={peak_speed:.1f})")
        if straightness < self.cfg.min_straightness:
            return reject(f"curved({straightness:.2f})")
        if open_ratio < self.cfg.min_open_ratio:
            return reject(f"not-open({open_ratio:.2f})")

        adx, ady = abs(dx), abs(dy)
        # Note: slot 0 = physical RIGHT hand, slot 1 = physical LEFT hand (mirrored webcam!)
        if adx >= ady * self.cfg.min_axis_ratio:
            if adx < self.cfg.min_travel_h:
                return reject(f"short-H({adx:.2f}p)")
            if dx < 0:
                if idx != 1:  # Must be physical LEFT hand (slot 1)
                    return reject("phys-R-return-left")
                event = "SWEEP_LEFT"
            else:
                if idx != 0:  # Must be physical RIGHT hand (slot 0)
                    return reject("phys-L-return-right")
                event = "SWEEP_RIGHT"
        elif ady >= adx * self.cfg.min_axis_ratio:
            if ady < self.cfg.min_travel_v:
                return reject(f"short-V({ady:.2f}p)")
            event = "SWEEP_UP" if dy < 0 else "SWEEP_DOWN"
        else:
            return reject(f"diagonal(dx={dx:+.1f},dy={dy:+.1f})")

        ok_fire, why = self._can_fire(event, t)
        self._clear_stroke(st)
        if not ok_fire:
            self._set_reject(f"{event}:{why}", t)
            return None

        self._record_fire(event, t)
        return event

    def _debug_state(self, t: float) -> dict:
        return {
            "trails": [list(s.trail) for s in self.slots],
            "speeds": [s.last_speed for s in self.slots],
            "active": [s.active for s in self.slots],
            "zoom_active": self.zoom_active,
            "reject": self.last_reject_reason if t < self.last_reject_until else "",
        }
