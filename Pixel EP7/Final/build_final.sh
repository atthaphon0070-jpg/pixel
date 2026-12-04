#!/usr/bin/env bash
# Mux picture + final mix, burn English subtitles, export stills.
set -euo pipefail
cd "$(dirname "$0")/.."
CLEAN_V="Render/ep7_clean_noaudio.mp4"
MIX="Audio_Mix/ep7_final_mix.wav"
OUT="Final/Pixel_EP07_Why_Does_Spicy_Food_Feel_Like_Fire.mp4"
NOSUB="Final/Pixel_EP07_clean_no_subtitles.mp4"

ffmpeg -v error -y -i "$CLEAN_V" -i "$MIX" -map 0:v -map 1:a -c:v copy -c:a aac -b:a 320k -ar 48000 \
  -shortest -movflags +faststart "$NOSUB"

ffmpeg -v error -y -i "$CLEAN_V" -i "$MIX" -map 0:v -map 1:a \
  -vf "ass=Subtitles/Pixel_EP07_English.ass:fontsdir=/usr/share/fonts/opentype/inter" \
  -c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p -profile:v high -r 30 \
  -c:a aac -b:a 320k -ar 48000 -shortest -movflags +faststart "$OUT"

ffmpeg -v error -y -ss 2.40 -i "$NOSUB" -frames:v 1 Final/cover_image.png
ffmpeg -v error -y -i "$OUT" -frames:v 1 Final/opening_frame.png
ffmpeg -v error -y -sseof -0.04 -i "$OUT" -frames:v 1 -update 1 Final/closing_frame.png
echo built
