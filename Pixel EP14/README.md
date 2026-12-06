# Pixel EP14 — Stuck Between Teeth (BioPixel by Boxer)

**Final file:** `Final/Pixel_EP14_Stuck_Between_Teeth.mp4` (1080×1920, 30 fps, H.264 + AAC, 52.3 s)

Everything is procedural 8-bit pixel art. Each frame is drawn on a 180×320 canvas and scaled up with nearest-neighbour, so every art pixel is a 6×6 block. The score and SFX are original chiptune synthesis, with no third-party audio. The narration is the original recording, used unmodified (`Audio_Original/EP14_Narration.mp3`).

## Rebuild
```
cd "Pixel EP14/Production_Scripts"
python3 render_video.py ../Render/EP14_video_only.mp4
python3 render_audio.py ..
ffmpeg -i ../Audio_Mix/EP14_Mix_premaster.wav -af loudnorm=I=-14:TP=-1.5:LRA=11 ../Audio_Mix/EP14_Final_Mix.wav
ffmpeg -i ../Render/EP14_video_only.mp4 -i ../Audio_Mix/EP14_Final_Mix.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -shortest -movflags +faststart ../Final/Pixel_EP14_Stuck_Between_Teeth.mp4
python3 export_assets.py ..
```
Requires Python 3 with Pillow and NumPy (SciPy is optional and speeds up the audio filters), plus ffmpeg.

## Folders
- `Subtitles/`: English SRT and the word-level alignment of the narration
- `Camera_Sequences/`: shot list and a storyboard contact sheet taken from the final render
- `Character_Assets/`, `Tooth_Gap_Environment/`, `Bacteria_Assets/`, `Food_Debris/`, `Toothpick_Attack/`, `Dental_Floss/`, `Dental_Anatomy/`: exported sprite and scene sheets
- `Music/`, `Sound_Effects/`, `Audio_Mix/`: score, SFX stem, premaster and the final −14 LUFS mix
