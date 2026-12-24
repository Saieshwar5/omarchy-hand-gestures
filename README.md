# Omarchy Hand Gestures (V4 Final)

Always-on, hands-free webcam gesture controller built specifically for **Omarchy (Hyprland Lua + Quickshell)** — combining **natural return-stroke-free hand sweeps**, **Window Mode navigation**, **0.2s instant static poses**, and **hands-free AI agent + voice dictation control**.

## Architecture

1. **MediaPipe 2-Hand Landmarks (`landmarks.py`):** Extracts wrist-centered, palm-scale-normalized coordinates (sitting & standing invariant) plus raw palm trajectories.
2. **Monotonic Stroke & Two-Hand Zoom Engine (`stroke_engine.py`):**
   - Uses a **One Euro Filter** + **palm-unit scaling** + **monotonic segmentation** (terminates cleanly at direction reversal so return strokes never corrupt sweeps).
   - **Hand-direction asymmetry:** Physical **Left hand** sweeping Right → Left = Left only; physical **Right hand** sweeping Left → Right = Right only. Return strokes are ignored by construction!
   - **Symmetric Two-Hand Zoom:** Both hands pushing together = **Zoom Out (Window Mode)**; both hands pulling apart = **Zoom In (Maximize & exit Window Mode)**.
3. **Brain 1 — Instant `0.2s` Static Pose MLP (`models/static_pose_v4.onnx`):** Single-frame classifier with 6-frame voting, release-to-retrigger toggles, hold-to-repeat steppers, and a **0.5s still-palm rule** so open-palm Play/Pause never collides with sweeps.
4. **Brain 2 — Deliberate `1.0s` Shutdown Net (`models/dynamic_motion_v4.onnx`):** 1D-CNN + BiGRU dedicated to safety-critical double-close Shutdown (5s cancelable countdown).
5. **Direct Hyprland Unix IPC Socket:** Dispatches workspace/window commands in `<1 ms` with distinct audio feedback (`paplay`) and an **amber active border** indicator while in Window Mode.

## Gestures

### Natural Navigation (Workspace Mode ↔ Window Mode)
| Gesture | Workspace Mode (default) | Window Mode *(after Zoom Out)* |
| :--- | :--- | :--- |
| **Left hand sweep Right → Left** | Left Workspace (`3 → 2 → 1`) | Focus window to the **Left** |
| **Right hand sweep Left → Right** | Right Workspace (`1 → 2 → 3`) | Focus window to the **Right** |
| **Either hand sweep Up / Down** | *(disabled)* | Focus window **Above / Below** |
| **Both hands push TOGETHER** | **Zoom Out → Enter Window Mode** *(amber border, un-maximizes to show all windows)* | — |
| **Both hands pull APART** | Maximize window | **Zoom In → Maximize chosen window & exit Window Mode** |

*(Backup: `👈` / `👉` horizontal pointing works in both modes too! Window Mode auto-exits after 10s of inactivity.)*

### Static Poses (`0.2s` Instant) & Power
| Gesture | Action | Omarchy Command |
| :--- | :--- | :--- |
| `☝️` **1 Finger Up** | Mute / Unmute | `omarchy-audio-output-volume mute-toggle` |
| `✋` **Open Palm** *(hold still 0.5s)* | Play / Pause *(YouTube / Chrome / Spotify)* | Native D-Bus MPRIS `PlayPause` |
| `👍` / `👎` **1 Hand Thumbs Up / Down** | Volume `+10%` / `-10%` *(hold to repeat)* | `omarchy-audio-output-volume +10 / -10` |
| `👍👍` / `👎👎` **2 Hands Thumbs Up / Down** | Brightness `+10%` / `-10%` *(hold to repeat)* | `omarchy-brightness-display +10% / 10%-` |
| `🤙` **Shaka ("Call Me")** | Toggle Voice Transcript / Dictation | `omarchy-dictation toggle` |
| `👌` **OK Sign** | Press Enter / Submit | `wtype -k Return` |
| `✌️` **Peace / V-Sign** | Focus / Open AI Agent *(Antigravity)* | `omarchy-launch-or-focus ^antigravity$ antigravity` |
| `📷` **Two-Hand L-Frame** *(hold 0.4s)* | Fullscreen Screenshot *(save + clipboard)* | `omarchy capture screenshot fullscreen save copy` |
| **Crossed Wrists (`X`)** | Lock Screen | `omarchy system lock` |
| **Both Hands Open → Close ×2** | Shutdown *(5s cancelable countdown)* | `omarchy system shutdown` |

## CLI Control (`gestures`)

```bash
gestures start      # Start always-on background service
gestures stop       # Stop service & release webcam
gestures restart    # Restart service
gestures toggle     # Toggle ON / OFF (bound to Super + Shift + H)
gestures status     # Show running state & recent logs
gestures logs       # Stream live gesture logs
gestures preview    # Live Debug HUD with hand trails & rejection reasons
gestures test       # Replay recorded clips & streams through the stroke engine
gestures calibrate  # Fit sweep thresholds to your own arm
gestures oops       # Dump last 4s of live landmarks to data_raw/_oops/
gestures list       # Print full cheat sheet
```
