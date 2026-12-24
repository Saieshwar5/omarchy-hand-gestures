# Omarchy Hand Gestures

Always-on, hands-free webcam gesture controller built specifically for **Omarchy (Hyprland Lua + Quickshell)** — designed for working comfortably while standing or directing AI agents without touching the keyboard.

## Architecture: 2-Speed Dual-Brain ONNX Engine

- **MediaPipe 2-Hand Landmarks (`landmarks.py`):** Extracts wrist-centered, scale-normalized 2-hand skeleton coordinates so gestures work identically whether sitting at your desk or standing 6+ feet away — independent of lighting or background.
- **Brain 1 — Instant `0.2s` Static Pose MLP (`models/static_pose_v4.onnx`):** Single-frame classifier with a 6-frame (~0.20s) sliding vote for instant, zero-blur static poses. Uses **release-to-retrigger** for toggles and smooth **hold-to-repeat** for steppers.
- **Brain 2 — Deliberate `1.0s` Motion Net (`models/dynamic_motion_v4.onnx`):** 1D-CNN + BiGRU sequence model dedicated to safety-critical dynamic Shutdown (with a 5-second cancelable countdown).

## Core 13 Reliable Gestures

| # | Gesture | Action | Omarchy / Hyprland Command |
| :-: | :--- | :--- | :--- |
| **1** | `☝️` **1 Index Finger Up** | Mute / Unmute | `omarchy-audio-output-volume mute-toggle` |
| **2** | `✋` **Open 5-Finger Palm** | Play / Pause *(YouTube / Chrome / Spotify)* | Native D-Bus MPRIS `PlayPause` |
| **3** | `👍` **1 Hand Thumbs Up** | Volume `+10%` *(hold to repeat)* | `omarchy-audio-output-volume +10` |
| **4** | `👎` **1 Hand Thumbs Down** | Volume `-10%` *(hold to repeat)* | `omarchy-audio-output-volume -10` |
| **5** | `👍👍` **2 Hands Thumbs Up** | Brightness `+10%` *(hold to repeat)* | `omarchy-brightness-display +10%` |
| **6** | `👎👎` **2 Hands Thumbs Down** | Brightness `-10%` *(hold to repeat)* | `omarchy-brightness-display 10%-` |
| **7** | `👈` **Point Horizontally Left** | Left Workspace (`3 → 2 → 1`) | `hyprctl dispatch 'hl.dsp.focus({ workspace = "N-1" })'` |
| **8** | `👉` **Point Horizontally Right** | Right Workspace (`1 → 2 → 3`) | `hyprctl dispatch 'hl.dsp.focus({ workspace = "N+1" })'` |
| **9** | `🤙` **Shaka ("Call Me")** | Toggle Voice Transcript / Dictation | `omarchy-dictation toggle` |
| **10** | `👌` **OK Sign** | Press Enter / Submit Prompt | `wtype -k Return` |
| **11** | `✌️` **Peace / V-Sign** | Focus / Open AI Agent *(Antigravity)* | `omarchy-launch-or-focus ^antigravity$ antigravity` |
| **12** | **Crossed Wrists (`X`)** | Lock Screen | `omarchy system lock` |
| **13** | **Both Hands Open → Close ×2** | Shutdown *(5s cancelable countdown)* | `omarchy system shutdown` |

## Quick Setup (Omarchy)

```bash
# 1. Create Python 3.12 venv and install runtime dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Download MediaPipe hand landmarker model
mkdir -p models
curl -fsSL -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

# 3. Test live with preview window (safe mode — poweroff disabled unless --enable-power is passed)
.venv/bin/python controller.py

# 4. Run always-on via systemd --user (auto-starts on login)
systemctl --user enable --now omarchy-gestures.service
```

### CLI Control (`gestures`)

Install the CLI helper onto your `PATH`:

```bash
chmod +x gestures
ln -sf "$(pwd)/gestures" ~/.local/bin/gestures
```

Then control the service from any terminal:

```bash
gestures start     # Start background controller
gestures stop      # Stop controller & free webcam
gestures restart   # Restart controller
gestures toggle    # Toggle ON / OFF
gestures status    # Show service & autostart status
gestures logs      # Stream live detections
gestures preview   # Open live webcam HUD (resumes service on Q)
gestures list      # Print the 11-gesture cheat sheet
gestures enable    # Enable autostart on boot
gestures disable   # Disable autostart on boot
```

### Hyprland Toggle Binding (`~/.config/hypr/bindings.lua`)

```lua
o.bind("SUPER + SHIFT + H", "Toggle Hand Gestures", "/path/to/omarchy-gestures/toggle_gestures.sh")
```

## Recording & Fine-Tuning Your Own Gestures

```bash
# Record 20 clips for any gesture defined in gestures.json
.venv/bin/python record_gesture.py --gesture 07_mute --count 20 --mode sitting

# Retrain both ONNX brains locally on CPU (~40s)
.venv/bin/python train_v4_dual.py
```
