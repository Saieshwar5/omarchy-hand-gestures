"""Offline Replay Test Harness for the V4 Stroke & Two-Hand Zoom Engine.

Replays:
  1) All raw clips in data_raw/ (23_sweep_up, 24_sweep_down, 25_screenshot)
  2) All continuous streams in data_raw/_streams/ (timed breakdown: normal vs sweeps vs zoom)
Prints exact detection rate, false triggers, and rejection reasons!
"""

from pathlib import Path
import numpy as np

from stroke_engine import StrokeConfig, StrokeEngine

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data_raw"
CFG_PATH = ROOT / "stroke_config.json"


def replay_clip(raw_arr: np.ndarray, cfg: StrokeConfig, fps: float = 30.0):
    eng = StrokeEngine(cfg)
    events = []
    rejects = []
    dt = 1.0 / fps
    for i in range(len(raw_arr)):
        t = i * dt
        ev, dbg = eng.update(raw_arr[i], t)
        if ev:
            events.append((t, ev))
        elif dbg["reject"] and (not rejects or rejects[-1] != dbg["reject"]):
            rejects.append(dbg["reject"])
    # Feed 4 empty frames at end to flush any stroke that reached clip end
    empty = np.full((2, 21, 3), np.nan, dtype=np.float32)
    for j in range(4):
        t = (len(raw_arr) + j) * dt
        ev, dbg = eng.update(empty, t)
        if ev:
            events.append((t, ev))
        elif dbg["reject"] and (not rejects or rejects[-1] != dbg["reject"]):
            rejects.append(dbg["reject"])
    return events, rejects


def main():
    cfg = StrokeConfig.load(CFG_PATH)
    print(f"=== STROKE ENGINE REPLAY TEST (cfg={CFG_PATH.name if CFG_PATH.exists() else 'defaults'}) ===\n")

    clip_expectations = [
        ("23_sweep_up", "SWEEP_UP"),
        ("24_sweep_down", "SWEEP_DOWN"),
        ("25_screenshot", None),
    ]

    for folder, expected in clip_expectations:
        p = RAW_DIR / folder
        if not p.exists():
            continue
        files = sorted(p.glob("*.npy"))
        hits, fps_wrong = 0, 0
        miss_reasons = []
        for f in files:
            events, rejects = replay_clip(np.load(f), cfg)
            names = [e[1] for e in events]
            if expected is None:
                if names:
                    fps_wrong += 1
                    miss_reasons.append(f"{f.name[-7:-4]}->{names}")
                else:
                    hits += 1
            else:
                if expected in names:
                    hits += 1
                    extra = [n for n in names if n != expected]
                    if extra:
                        fps_wrong += 1
                else:
                    miss_reasons.append(f"{f.name[-7:-4]}: got={names}, rej={rejects[:2]}")
        total = len(files)
        print(f"Folder {folder:15s} (expect={str(expected):10s}): {hits:2d}/{total:2d} ({hits/max(total,1)*100:5.1f}%) | extra_wrong={fps_wrong}")
        for m in miss_reasons[:6]:
            print(f"   miss: {m}")

    streams = sorted((RAW_DIR / "_streams").glob("*.npz"))
    for sp in streams:
        print(f"\n=== CONTINUOUS STREAM: {sp.name} ===")
        d = np.load(sp)
        raw, ts = d["raw"], d["ts"]
        eng = StrokeEngine(cfg)
        ev_log = []
        rej_log = []
        for i in range(len(ts)):
            ev, dbg = eng.update(raw[i], float(ts[i]))
            if ev:
                ev_log.append((float(ts[i]), ev))
            elif dbg["reject"] and (not rej_log or rej_log[-1][1] != dbg["reject"]):
                rej_log.append((float(ts[i]), dbg["reject"]))

        phases = [
            (0, 20, "0-20s  NORMAL LIFE (expect 0)"),
            (20, 30, "20-30s 4x LEFT SWEEP (expect SWEEP_LEFT)"),
            (30, 40, "30-40s 4x RIGHT SWEEP (expect SWEEP_RIGHT)"),
            (40, 50, "40-50s 4x ZOOM OUT (expect ZOOM_OUT)"),
            (50, 62, "50-60s 4x ZOOM IN (expect ZOOM_IN)"),
        ]
        for a, b, label in phases:
            evs = [(round(t, 1), e) for t, e in ev_log if a <= t < b]
            rejs = [(round(t, 1), r) for t, r in rej_log if a <= t < b]
            print(f"  {label:42s} -> {len(evs)} events: {evs}")
            if rejs:
                print(f"     rejects: {rejs[:8]}")


if __name__ == "__main__":
    main()
