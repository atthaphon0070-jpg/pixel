#!/usr/bin/env bash
# Full production build for Pixel EP8. Run from anywhere.
set -euo pipefail
P="$(cd "$(dirname "$0")" && pwd)"
cd "$P"

echo "[1/6] character sheets + reusable sprites"
python3 Animation/src/sheets.py

echo "[2/6] music, SFX, ambience, narration bus, ducked premix"
python3 Audio_Mix/src/audio.py

echo "[3/6] mastering to -14 LUFS / <= -1 dBTP"
ffmpeg -v error -y -i Audio_Mix/EP08_premaster.wav -af \
  "acompressor=threshold=-26dB:ratio=2.5:attack=8:release=150:knee=6,volume=15.8dB,alimiter=limit=0.79:attack=3:release=80:level=false,aresample=192000,alimiter=limit=0.84:level=false,aresample=48000" \
  -c:a pcm_s24le Audio_Mix/EP08_final_mix.wav

echo "[4/6] subtitles"
python3 Subtitles/make_subs.py

echo "[5/6] animation render (1080x1920, 30 fps)"
(cd Animation/src && python3 render.py video 4)

echo "[6/6] mux"
ffmpeg -v error -y -i Render/clean_video_noaudio.mp4 -i Audio_Mix/EP08_final_mix.wav \
  -map 0:v -map 1:a -c:v libx264 -preset slow -crf 20 -pix_fmt yuv420p -tune animation \
  -c:a aac -b:a 256k -ar 48000 -ac 2 -movflags +faststart -shortest \
  Final/Pixel_EP08_Why_Do_Erections_Happen_CLEAN_no_subtitles.mp4
ffmpeg -v error -y -i Render/clean_video_noaudio.mp4 -i Audio_Mix/EP08_final_mix.wav \
  -map 0:v -map 1:a -vf "ass=Subtitles/Pixel_EP08_subtitles_burnin.ass" \
  -c:v libx264 -preset slow -crf 20 -pix_fmt yuv420p -tune animation \
  -c:a aac -b:a 256k -ar 48000 -ac 2 -movflags +faststart -shortest \
  Final/Pixel_EP08_Why_Do_Erections_Happen.mp4
echo done
