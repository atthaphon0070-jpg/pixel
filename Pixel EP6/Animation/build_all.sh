#!/usr/bin/env bash
# Full rebuild of Pixel EP6 from the original narration (run from "Pixel EP6/").
# Requires: python3 (numpy, pillow, scipy, pyloudnorm), ffmpeg.
set -euo pipefail
python3 Animation/timeline.py Subtitles/Pixel_EP06_English.srt
python3 Animation/audio.py Audio_Mix
ffmpeg -y -v error -i Audio_Mix/mix_premaster_f32.wav -af "volume=-6dB,acompressor=threshold=-22dB:ratio=2.5:attack=5:release=150,alimiter=limit=0.79:attack=3:release=80:level=false" -c:a pcm_f32le Audio_Mix/tmp1.wav
L=$(ffmpeg -i Audio_Mix/tmp1.wav -af ebur128 -f null - 2>&1 | grep -A1 "Integrated loudness" | grep "I:" | awk '{print $2}')
G=$(python3 -c "print(-14-($L))")
ffmpeg -y -v error -i Audio_Mix/tmp1.wav -af "volume=${G}dB,alimiter=limit=0.79:attack=2:release=80:level=false" -c:a pcm_s24le Audio_Mix/Pixel_EP06_master_mix.wav
rm Audio_Mix/tmp1.wav
python3 Animation/render.py --subs Subtitles/Pixel_EP06_English.srt --out Render/video_subs.mp4 --clean Render/video_clean.mp4
for v in subs clean; do
  out=Final/Pixel_EP06_Can_Tiny_Swimmers_Survive_Your_Stomach.mp4
  [ "$v" = clean ] && out=Final/Pixel_EP06_Can_Tiny_Swimmers_Survive_Your_Stomach_CLEAN_no_subtitles.mp4
  ffmpeg -y -v error -i Render/video_$v.mp4 -i Audio_Mix/Pixel_EP06_master_mix.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -ar 48000 -movflags +faststart -t 58 "$out"
done
python3 Animation/make_assets.py .
python3 Animation/make_cover.py Final/Pixel_EP06_Cover.png
