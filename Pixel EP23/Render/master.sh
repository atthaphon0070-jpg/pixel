#!/usr/bin/env bash
# Build audio stems, master to ~-14 LUFS / -1 dBTP, and mux the final MP4.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 Render/audio.py
ffmpeg -v error -y -i Audio_Mix/EP23_premaster.wav -af "volume=7dB,alimiter=limit=0.84:attack=3:release=60:level=false" -ar 44100 Audio_Mix/EP23_limited.wav
J=$(ffmpeg -hide_banner -i Audio_Mix/EP23_limited.wav -af loudnorm=I=-14:TP=-1.2:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
M=$(echo "$J" | python3 -c "import json,sys;d=json.load(sys.stdin);print(f\"measured_I={d['input_i']}:measured_TP={d['input_tp']}:measured_LRA={d['input_lra']}:measured_thresh={d['input_thresh']}:offset={d['target_offset']}\")")
ffmpeg -v error -y -i Audio_Mix/EP23_limited.wav -af "loudnorm=I=-14:TP=-1.2:LRA=11:$M:linear=true" -ar 48000 Audio_Mix/EP23_master.wav
ffmpeg -v error -y -i Render/EP23_video_silent.mp4 -i Audio_Mix/EP23_master.wav -map 0:v -map 1:a \
  -c:v libx264 -preset slow -crf 19 -tune animation -pix_fmt yuv420p -c:a aac -b:a 256k -ar 48000 -shortest \
  -movflags +faststart "Final/Pixel_EP23_The_Toilet_Apocalypse.mp4"
ffmpeg -hide_banner -i "Final/Pixel_EP23_The_Toilet_Apocalypse.mp4" -af ebur128=peak=true -f null - 2>&1 | grep -A14 Summary | grep -E " I:|Peak:"
