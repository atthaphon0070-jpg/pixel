# Pixel EP2 — What Happens If You Pull a Hangnail?

Cinematic BioPixel science short · 1080×1920 · 30 fps · 74.0 s · H.264 + AAC

## Deliverables
| File | What |
|---|---|
| `Final/Pixel_EP02_What_Happens_If_You_Pull_A_Hangnail.mp4` | Final video with burned-in English subtitles |
| `Final/Pixel_EP02_What_Happens_If_You_Pull_A_Hangnail_CLEAN.mp4` | Same video without subtitles (branding + labels kept) |
| `Final/Pixel_EP02_Cover.png` | Cover / thumbnail image (1080×1920) |
| `Subtitles/Pixel_EP02_What_Happens_If_You_Pull_A_Hangnail.srt` | Subtitle file, timed to the narration as placed in the film |
| `Subtitles/narration_transcript.txt` | Transcript of each narration file and its start time |
| `Subtitles/narration_words.json` | Word-level timestamps (Whisper small, run locally) |
| `Sound_Effects/` | Synthesized SFX one-shots plus music, ambience and SFX stems |
| `Assets/Narration/` | Original narration files (unchanged copies) |

## Narration placement
VOICE FILE 1 → 0.20 s · 2 → 8.70 s · 3 → 18.45 s · 4 → 27.35 s · 5 → 38.30 s · 6 → 49.45 s · 7 → 58.60 s

## Editable project (`Animation/`)
Everything is procedural Python, with no external art assets. Edit the code and re-render.

- `engine.py`: 360×640 pixel canvas (shown at 3× nearest-neighbour), palette ramps with Bayer dithering, noise, Voronoi cells, camera, easing
- `ext_scene.py`: macro fingertip world (finger, nail, hangnail, thumb, scissors, cotton swab, oil dropper)
- `micro_scene.py`: cross-section world (nail plate, skin layers, cells, capillaries, nerves, pain signals, wound, bacteria, immune cells, healing)
- `timeline.py`: narration offsets, camera keys, per-frame story state, pixel-dissolve transitions
- `render.py`: bloom, vignette, labels, branding, subtitles, and encoding (both versions in one pass)
- `audio.py`: sound design, music bed, ducking and the narration mix

Rebuild:
```bash
cd "Pixel EP2/Animation"
python3 audio.py                       # -> Render/mix.wav + Sound_Effects/
python3 render.py                      # -> Render/video_subs.mp4 + Render/video_clean.mp4
python3 render.py --preview 5.5,34     # -> Render/preview_*.png stills
```
Requirements: Python 3, numpy, scipy, Pillow, ffmpeg, and the Inter font.
