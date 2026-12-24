#!/usr/bin/env bash
# Toggle the always-on Omarchy Hand Gesture service (Super + Shift + H)
if systemctl --user is-active --quiet omarchy-gestures.service; then
  systemctl --user stop omarchy-gestures.service
  notify-send -t 1800 "Omarchy Gestures" "OFF (Paused)"
else
  systemctl --user start omarchy-gestures.service
  notify-send -t 1800 "Omarchy Gestures" "ON (Active)"
fi
