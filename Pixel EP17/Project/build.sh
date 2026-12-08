#!/usr/bin/env bash
# Full rebuild of BioPixel EP17 from the original narration.
set -euo pipefail
cd "$(dirname "$0")"
python3 render.py          # picture -> Render/video_subs.mp4, Render/video_clean.mp4
python3 audio.py           # score + sfx + ambience + ducking + mastering -> Audio_Mix/
python3 export_assets.py   # SRT, sprite sheets, anatomy/route assets
cd ..
ffmpeg -loglevel error -y -i Render/video_subs.mp4 -i Audio_Mix/EP17_final_mix.wav -map 0:v -map 1:a \
  -c:v copy -c:a aac -b:a 192k -ar 48000 -shortest -movflags +faststart Final/Pixel_EP17_The_Great_Escape.mp4
ffmpeg -loglevel error -y -i Render/video_clean.mp4 -i Audio_Mix/EP17_final_mix.wav -map 0:v -map 1:a \
  -c:v copy -c:a aac -b:a 192k -ar 48000 -shortest -movflags +faststart Final/Pixel_EP17_The_Great_Escape_CLEAN_no_subtitles.mp4
echo built
