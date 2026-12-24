"""Rule-based Stroke & Peak-Tracking Two-Hand Zoom Engine (V4.1).

Upgrades over V4.0:
  1. Fast One Euro velocity response (d_cutoff=5.0 Hz) + 5-frame pre-roll buffer so
     every sweep measures from the TRUE start of hand motion instead of the midpoint.
  2. Option A Horizontal Sweeps: ANY hand sweeping Right->Left = SWEEP_LEFT,
     ANY hand sweeping Left->Right = SWEEP_RIGHT, with opposite-direction return-stroke
     blocking (0.85s) so bringing your hand back never double-triggers.
  3. No brittle 2D `not-open` fist filter on sweeps (natural edge-on sweeps foreshorten
     2D fingertips); relies on travel, peak speed, straightness, axis dominance, and
     desk-height guard instead.
  4. Mode-aware Peak/Valley Two-Hand Zoom:
     - Tracks rolling 0.65s inter-palm distance peak (for ZOOM_OUT) and valley (for ZOOM_IN)
     - Spreading your hands wide to get ready for ZOOM_OUT simply updates the peak
       without locking or blocking!
     - Controller passes allow_zoom_out / allow_zoom_in / allow_vertical based on
       Workspace Mode vs Window Mode so ignored vertical lifts NEVER waste cooldown.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
from pathlib import Path

import numpy as np


class OneEuroFilter1D:
    def __init__(self, min_cutoff: float = 2.2, beta: float = 0.15, d_cutoff: float = 5.0):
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
    def __init__(self, min_cutoff: float = 2.2, beta: float = 0.15, d_cutoff: float = 5.0):
        self.fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def update(self, x: float, y: float, t: float) -> tuple[float, float, float, float]:
        xh, vx = self.fx.update(x, t)
        yh, vy = self.fy.update(y, t)
        return xh, yh, vx, vy


@dataclasses.dataclass
class StrokeConfig:
    start_speed: float = 1.5        # palm-units / s to start a monotonic stroke
    end_speed: float = 0.65         # palm-units / s to terminate
    end_frames: int = 2
    min_duration: float = 0.07
    max_duration: float = 1.05
    min_travel_h: float = 1.10      # palm units for horizontal sweep (measured from pre-roll start)
    min_travel_v: float = 1.25      # palm units for vertical sweep
    min_peak_speed: float = 2.0     # palm-units / s
    min_straightness: float = 0.72  # net_disp / path_len
    min_axis_ratio: float = 1.40    # dominant / secondary axis
    max_palm_y: float = 0.88        # ignore hands resting down at desk edge
    global_refractory: float = 0.35
    opposite_refractory: float = 0.85
    # Two-hand Peak/Valley Zoom thresholds
    zoom_window_sec: float = 0.70   # rolling lookback window for peak/valley distance
    zoom_min_dt: float = 0.08       # minimum push/pull duration (rejects 1-frame glitches)
    zoom_out_min_start: float = 1.65  # hands must start at least this far apart (palm units)
    zoom_out_ratio: float = 0.65    # dist_now / d_max <= 0.65 (closed by >=35%)
    zoom_out_min_drop: float = 0.85 # d_max - dist_now >= 0.85 palm units
    zoom_in_ratio: float = 1.50     # dist_now / d_min >= 1.50 (expanded by >=50%)
    zoom_in_min_gain: float = 0.90  # dist_now - d_min >= 0.90 palm units
    zoom_min_hand_move: float = 0.25  # BOTH hands must each move >= 0.25p in opposite directions
    zoom_refractory: float = 0.75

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
}


def palm_metrics(pts21: np.ndarray) -> tuple[float, float, float, bool]:
    """From (21, 3) raw image-space landmarks return (cx, cy, palm_size, is_open_hand)."""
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
    # Pre-roll buffer captures the true start of motion before speed crosses threshold
    preroll: collections.deque = dataclasses.field(default_factory=lambda: collections.deque(maxlen=6))
    # Monotonic active stroke
    active: bool = False
    axis: str | None = None      # "H" or "V" locked once motion begins
    sign: int = 0                # -1 or +1 along locked axis
    slow_frames: int = 0
    samples: list = dataclasses.field(default_factory=list)  # (t, x, y, palm)
    peak_speed: float = 0.0
    trail: collections.deque = dataclasses.field(default_factory=lambda: collections.deque(maxlen=28))
    last_speed: float = 0.0
    last_pos: tuple[float, float] | None = None


class StrokeEngine:
    """Fast Pre-Roll Monotonic Stroke & Peak/Valley Two-Hand Zoom Engine."""

    def __init__(self, cfg: StrokeConfig | None = None):
        self.cfg = cfg or StrokeConfig()
        self.slots = [HandSlotState(), HandSlotState()]
        self.last_event_time = -10.0
        self.last_event_name: str | None = None
        self.last_by_type: dict[str, float] = {}
        self.last_reject_reason: str = ""
        self.last_reject_until: float = 0.0

        # Two-hand Zoom peak/valley rolling history: (t, dist_hat, x_left, x_right, avg_palm)
        self.zoom_hist: collections.deque = collections.deque(maxlen=40)
        self.zoom_d_filt = OneEuroFilter1D(min_cutoff=3.5, beta=0.12, d_cutoff=5.0)
        self.zoom_missing = 0
        self.zoom_vel = 0.0

    def reset(self):
        for s in self.slots:
            s.filt.reset()
            s.palm_ema = None
            s.missing_frames = 0
            s.preroll.clear()
            self._clear_stroke(s)
            s.trail.clear()
            s.last_speed = 0.0
            s.last_pos = None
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
        self.zoom_hist.clear()
        self.zoom_d_filt.reset()
        self.zoom_missing = 0
        self.zoom_vel = 0.0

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
        if abs(self.zoom_vel) >= 1.3:
            return True
        return any(s.active or s.last_speed >= self.cfg.start_speed * 0.90 for s in self.slots)

    def _start_stroke_with_preroll(self, st: HandSlotState, axis: str, sign: int, cur_sample: tuple, speed_p: float):
        st.active = True
        st.axis = axis
        st.sign = sign
        st.slow_frames = 0
        st.peak_speed = speed_p

        # Walk backward through preroll to grab the true start of this monotonic motion
        t_now = cur_sample[0]
        coord_idx = 1 if axis == "H" else 2
        picked = [cur_sample]
        prev = cur_sample
        for cand in reversed(st.preroll):
            if t_now - cand[0] > 0.18:
                break
            delta = (prev[coord_idx] - cand[coord_idx]) * sign
            # Include frames that moved in the same direction (or the stationary anchor right before)
            if delta >= -0.008:
                picked.append(cand)
                prev = cand
                if delta < 0.004:
                    break  # Reached the pre-motion anchor!
            else:
                break
        picked.reverse()
        st.samples = picked

    def update(
        self,
        raw_2x21x3: np.ndarray,
        t: float,
        allow_zoom_out: bool = True,
        allow_zoom_in: bool = True,
        allow_vertical: bool = True,
    ) -> tuple[str | None, dict]:
        present = []
        frame_info = [None, None]

        for idx in (0, 1):
            st = self.slots[idx]
            pts = raw_2x21x3[idx]
            if np.isnan(pts[0, 0]):
                st.missing_frames += 1
                st.last_speed = 0.0
                if st.missing_frames >= 3:
                    ev = self._evaluate_stroke(idx, t, final=True, allow_vertical=allow_vertical) if st.active else None
                    st.filt.reset()
                    st.palm_ema = None
                    st.preroll.clear()
                    st.trail.clear()
                    st.last_pos = None
                    if ev is not None:
                        return ev, self._debug_state(t)
                continue

            st.missing_frames = 0
            cx, cy, palm, _ = palm_metrics(pts)
            st.palm_ema = palm if st.palm_ema is None else (0.30 * palm + 0.70 * st.palm_ema)
            xh, yh, vx, vy = st.filt.update(cx, cy, t)
            vx_p = vx / st.palm_ema
            vy_p = vy / st.palm_ema
            speed_p = math.hypot(vx_p, vy_p)

            st.last_speed = speed_p
            st.last_pos = (xh, yh)
            st.trail.append((xh, yh))
            present.append(idx)
            frame_info[idx] = (xh, yh, vx_p, vy_p, speed_p, st.palm_ema)

        # ==================== 1. TWO-HAND PEAK/VALLEY ZOOM ====================
        if len(present) == 2:
            self.zoom_missing = 0
            for idx in (0, 1):
                self._clear_stroke(self.slots[idx])
                self.slots[idx].preroll.clear()

            x0, y0, _, _, _, p0 = frame_info[0]
            x1, y1, _, _, _, p1 = frame_info[1]
            # Sort left-on-screen vs right-on-screen regardless of slot swap
            if x0 <= x1:
                xl, yl, xr, yr = x0, y0, x1, y1
            else:
                xl, yl, xr, yr = x1, y1, x0, y0

            avg_palm = max(0.5 * (p0 + p1), 0.04)
            raw_dist = (xr - xl) / avg_palm
            dist_hat, d_vel = self.zoom_d_filt.update(raw_dist, t)
            self.zoom_vel = d_vel

            # Only record history when hands aren't resting at the very bottom desk edge
            if max(yl, yr) < self.cfg.max_palm_y + 0.04:
                self.zoom_hist.append((t, dist_hat, xl, xr, avg_palm))
            while self.zoom_hist and (t - self.zoom_hist[0][0] > self.cfg.zoom_window_sec):
                self.zoom_hist.popleft()

            if len(self.zoom_hist) >= 4 and max(yl, yr) < self.cfg.max_palm_y + 0.04:
                # --- Check ZOOM_OUT (pushing both hands TOGETHER from recent peak) ---
                if allow_zoom_out and d_vel < -0.5:
                    peak = max(self.zoom_hist, key=lambda h: h[1])
                    t_pk, d_pk, xl_pk, xr_pk, palm_pk = peak
                    dt_pk = t - t_pk
                    if dt_pk >= self.cfg.zoom_min_dt and d_pk >= self.cfg.zoom_out_min_start:
                        ratio = dist_hat / max(d_pk, 0.35)
                        drop = d_pk - dist_hat
                        ref_palm = 0.5 * (avg_palm + palm_pk)
                        l_in = (xl - xl_pk) / ref_palm
                        r_in = (xr_pk - xr) / ref_palm
                        if (
                            ratio <= self.cfg.zoom_out_ratio
                            and drop >= self.cfg.zoom_out_min_drop
                            and l_in >= self.cfg.zoom_min_hand_move
                            and r_in >= self.cfg.zoom_min_hand_move
                        ):
                            ok_fire, why = self._can_fire("ZOOM_OUT", t)
                            self.zoom_hist.clear()
                            if ok_fire:
                                self._record_fire("ZOOM_OUT", t)
                                return "ZOOM_OUT", self._debug_state(t)
                            self._set_reject(f"ZOOM_OUT:{why}", t)

                # --- Check ZOOM_IN (pulling both hands APART from recent valley) ---
                if allow_zoom_in and d_vel > 0.5:
                    valley = min(self.zoom_hist, key=lambda h: h[1])
                    t_vl, d_vl, xl_vl, xr_vl, palm_vl = valley
                    dt_vl = t - t_vl
                    if dt_vl >= self.cfg.zoom_min_dt:
                        ratio = dist_hat / max(d_vl, 0.50)
                        gain = dist_hat - d_vl
                        ref_palm = 0.5 * (avg_palm + palm_vl)
                        l_out = (xl_vl - xl) / ref_palm
                        r_out = (xr - xr_vl) / ref_palm
                        if (
                            ratio >= self.cfg.zoom_in_ratio
                            and gain >= self.cfg.zoom_in_min_gain
                            and l_out >= self.cfg.zoom_min_hand_move
                            and r_out >= self.cfg.zoom_min_hand_move
                        ):
                            ok_fire, why = self._can_fire("ZOOM_IN", t)
                            self.zoom_hist.clear()
                            if ok_fire:
                                self._record_fire("ZOOM_IN", t)
                                return "ZOOM_IN", self._debug_state(t)
                            self._set_reject(f"ZOOM_IN:{why}", t)

            return None, self._debug_state(t)

        # Reset two-hand zoom history if one/both hands disappeared for >= 4 frames
        self.zoom_vel = 0.0
        if self.zoom_hist:
            self.zoom_missing += 1
            if self.zoom_missing >= 4:
                self._reset_zoom()

        # ==================== 2. ONE-HAND PRE-ROLL MONOTONIC STROKES ====================
        if len(present) == 1:
            idx = present[0]
            st = self.slots[idx]
            xh, yh, vx_p, vy_p, speed_p, palm = frame_info[idx]
            cur_sample = (t, xh, yh, palm)

            if not st.active:
                if speed_p >= self.cfg.start_speed and yh < self.cfg.max_palm_y:
                    axis = "H" if abs(vx_p) >= abs(vy_p) else "V"
                    sign = (-1 if vx_p < 0 else 1) if axis == "H" else (-1 if vy_p < 0 else 1)
                    if axis == "V" and not allow_vertical:
                        st.preroll.append(cur_sample)
                        return None, self._debug_state(t)
                    self._start_stroke_with_preroll(st, axis, sign, cur_sample, speed_p)
                else:
                    st.preroll.append(cur_sample)
            else:
                axis_v = vx_p if st.axis == "H" else vy_p
                reversed_dir = (axis_v * st.sign) < -0.55

                if reversed_dir:
                    ev = self._evaluate_stroke(idx, t, final=True, allow_vertical=allow_vertical)
                    st.preroll.clear()
                    st.preroll.append(cur_sample)
                    if ev is not None:
                        return ev, self._debug_state(t)
                    if speed_p >= self.cfg.start_speed and yh < self.cfg.max_palm_y:
                        axis = "H" if abs(vx_p) >= abs(vy_p) else "V"
                        sign = (-1 if vx_p < 0 else 1) if axis == "H" else (-1 if vy_p < 0 else 1)
                        if not (axis == "V" and not allow_vertical):
                            self._start_stroke_with_preroll(st, axis, sign, cur_sample, speed_p)
                    return None, self._debug_state(t)

                st.samples.append(cur_sample)
                st.peak_speed = max(st.peak_speed, speed_p)
                dt = t - st.samples[0][0]

                # Instant mid-stroke fire once monotonic travel + straightness cleanly pass
                ev = self._evaluate_stroke(idx, t, final=False, allow_vertical=allow_vertical)
                if ev is not None:
                    st.preroll.clear()
                    return ev, self._debug_state(t)

                if speed_p < self.cfg.end_speed:
                    st.slow_frames += 1
                else:
                    st.slow_frames = 0

                if st.slow_frames >= self.cfg.end_frames or dt >= self.cfg.max_duration:
                    ev = self._evaluate_stroke(idx, t, final=True, allow_vertical=allow_vertical)
                    st.preroll.clear()
                    st.preroll.append(cur_sample)
                    if ev is not None:
                        return ev, self._debug_state(t)

        return None, self._debug_state(t)

    def _evaluate_stroke(self, idx: int, t: float, final: bool, allow_vertical: bool = True) -> str | None:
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

        t0, x0, y0, _ = samples[0]
        t1, x1, y1, _ = samples[-1]
        dur = t1 - t0
        if dur < self.cfg.min_duration:
            return reject(f"too-fast({dur:.2f}s)")
        if dur > self.cfg.max_duration:
            return reject(f"bad-dur({dur:.2f}s)")

        # Reject desk-level fidgeting
        mean_y = float(np.mean([s[2] for s in samples]))
        if mean_y > self.cfg.max_palm_y:
            return reject(f"too-low(y={mean_y:.2f})")

        med_palm = max(float(np.median([s[3] for s in samples])), 0.04)
        dx = (x1 - x0) / med_palm
        dy = (y1 - y0) / med_palm
        net_disp = math.hypot(dx, dy)

        path_len = 0.0
        for a, b in zip(samples, samples[1:]):
            path_len += math.hypot(b[1] - a[1], b[2] - a[2]) / med_palm
        straightness = net_disp / max(path_len, 1e-4)

        if peak_speed < self.cfg.min_peak_speed:
            return reject(f"slow(pk={peak_speed:.1f})")
        if straightness < self.cfg.min_straightness:
            return reject(f"curved({straightness:.2f})")

        adx, ady = abs(dx), abs(dy)
        # Option A: ANY hand moving Right->Left = SWEEP_LEFT, Left->Right = SWEEP_RIGHT
        if adx >= ady * self.cfg.min_axis_ratio:
            if adx < self.cfg.min_travel_h:
                return reject(f"short-H({adx:.2f}p)")
            event = "SWEEP_LEFT" if dx < 0 else "SWEEP_RIGHT"
        elif ady >= adx * self.cfg.min_axis_ratio:
            if not allow_vertical:
                if final:
                    self._clear_stroke(st)
                return None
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
            "zoom_active": abs(self.zoom_vel) >= 1.3,
            "reject": self.last_reject_reason if t < self.last_reject_until else "",
        }
