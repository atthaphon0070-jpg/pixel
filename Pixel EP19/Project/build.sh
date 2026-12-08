#!/usr/bin/env bash
# Rebuild BioPixel EP19 end-to-end. Requires: python3 (numpy, pillow, scipy), ffmpeg.
set -euo pipefail
cd "$(dirname "$0")"
EP=".."
mkdir -p "$EP/Render" "$EP/Final" "$EP/Audio_Mix" "$EP/Music" "$EP/Subtitles"
python3 audio.py                                    # score + SFX + ducked premix + stems
ffmpeg -v error -y -i "$EP/Audio_Mix/premix.wav" \
  -af "volume=17.4dB,alimiter=limit=0.80:attack=2:release=50:level=disabled,aresample=48000" \
  -ar 48000 -c:a pcm_s16le "$EP/Audio_Mix/master_mix.wav"   # ~ -14.4 LUFS / -1.0 dBTP
python3 render.py                                   # video masters + SRT
ffmpeg -v error -y -i "$EP/Render/video_subtitled.mp4" -i "$EP/Audio_Mix/master_mix.wav" -map 0:v -map 1:a \
  -c:v copy -c:a aac -b:a 256k -shortest -movflags +faststart "$EP/Final/Pixel_EP19_The_Ant_Abduction.mp4"
ffmpeg -v error -y -i "$EP/Render/video_clean.mp4" -i "$EP/Audio_Mix/master_mix.wav" -map 0:v -map 1:a \
  -c:v copy -c:a aac -b:a 256k -shortest -movflags +faststart "$EP/Final/Pixel_EP19_The_Ant_Abduction_CLEAN_no_subtitles.mp4"
python3 export_assets.py
