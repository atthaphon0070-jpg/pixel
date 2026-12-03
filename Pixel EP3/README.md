# Pixel EP3 — Why Does Stubbing Your Toe Hurt So Much?

Cinematic BioPixel short, 1080×1920, 30 fps, 68.4 s, H.264 + AAC.

## Final/
- `Pixel_EP03_Why_Does_Stubbing_Your_Toe_Hurt_So_Much.mp4`: main video with subtitles
- `..._CLEAN_no_subtitles.mp4`: the same video without subtitles (branding and labels kept)
- `Pixel_EP03_Why_Does_Stubbing_Your_Toe_Hurt_So_Much.srt`: English subtitles
- `Pixel_EP03_cover.png`: cover image

## Editable project (Animation/)
Everything is procedural Python (numpy/scipy/Pillow + ffmpeg):
- `bp_main.py`: master timeline, cameras, labels, subtitles, overlays, renderer
- `bp_external.py`: room, chair and foot scene · `bp_internal.py`: toe cross-section world · `bp_body.py`: nervous-system view
- `bp_audio.py`: synthesized sound design and narration mix · `project_timeline.json`: timing summary

Rebuild:
```
cd Animation
python3 bp_main.py srt
python3 bp_main.py render      # writes Render/video_subs.mp4 + video_clean.mp4
python3 bp_audio.py            # writes Render/mix_raw.wav
```
Then loudnorm to −14 LUFS and mux (see the commit history for the exact ffmpeg commands).

## Narration
The original 7 voice files are in `Assets/Narration/` (unchanged), placed at
0.30, 8.90, 17.40, 26.80, 37.00, 46.55 and 57.55 s.
