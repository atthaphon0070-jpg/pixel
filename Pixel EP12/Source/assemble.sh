#!/bin/bash
# Final assembly: concat video segments, master audio (-14 LUFS, -1 dBTP), mux.
set -e
cd "$(dirname "$0")/.."
PRE=Audio_Mix/mix_premaster.wav
J=$(ffmpeg -hide_banner -nostats -i $PRE -af loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
g(){ echo "$J" | python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])"; }
ffmpeg -loglevel error -y -i $PRE -af "loudnorm=I=-14:TP=-1.5:LRA=11:measured_I=$(g input_i):measured_TP=$(g input_tp):measured_LRA=$(g input_lra):measured_thresh=$(g input_thresh):offset=$(g target_offset):linear=true,aresample=48000" -c:a pcm_s16le Audio_Mix/Pixel_EP12_master_mix.wav
for v in subs clean; do
  ffmpeg -loglevel error -y -f concat -safe 0 -i Render/list_$v.txt -c copy Render/video_$v.mp4
done
ffmpeg -loglevel error -y -i Render/video_subs.mp4 -i Audio_Mix/Pixel_EP12_master_mix.wav -map 0:v -map 1:a \
  -c:v libx264 -preset slow -crf 19 -profile:v high -pix_fmt yuv420p -movflags +faststart -c:a aac -b:a 256k -shortest \
  Final/Pixel_EP12_The_Wrong_Tunnel.mp4
ffmpeg -loglevel error -y -i Render/video_clean.mp4 -i Audio_Mix/Pixel_EP12_master_mix.wav -map 0:v -map 1:a \
  -c:v libx264 -preset slow -crf 19 -profile:v high -pix_fmt yuv420p -movflags +faststart -c:a aac -b:a 256k -shortest \
  Final/Pixel_EP12_The_Wrong_Tunnel_CLEAN_no_subtitles.mp4
echo assembled
