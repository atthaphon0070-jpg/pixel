#!/bin/bash
# Final deliverables: integer nearest-neighbour 3x upscale (360x640 -> 1080x1920) + ASS overlay + AAC mix.
set -e
EP="${1:-..}"
cd "$EP"
M=Render/EP13_pixel_master_360x640.mkv
A=Audio_Mix/EP13_Final_Mix.wav
enc() { # $1 ass  $2 out
  ffmpeg -v error -y -i "$M" -i "$A" -filter_complex "[0:v]scale=1080:1920:flags=neighbor,ass=$1,format=yuv420p[v]" \
    -map "[v]" -map 1:a -c:v libx264 -preset slow -crf 15 -profile:v high -r 30 -c:a aac -b:a 256k -ar 48000 \
    -shortest -movflags +faststart "$2"
}
enc Subtitles/EP13_subtitles_branding.ass Final/Pixel_EP13_The_Eye_Accident.mp4
enc Subtitles/EP13_branding_only.ass Final/Pixel_EP13_The_Eye_Accident_CLEAN_no_subtitles.mp4
