# BioPixel by Boxer — EP.10 · Tiny Swimmers Universe
## The Birth of Three Swimmers (BioPixel 3.0)

**Final video:** `Final/Pixel_EP10_The_Birth_Of_Three_Swimmers.mp4`
(1080 × 1920, 30 fps, H.264 + AAC, 84.6 s, burned-in English subtitles)

### Deliverables
| Item | Path |
|---|---|
| Final episode (subtitled) | `Final/Pixel_EP10_The_Birth_Of_Three_Swimmers.mp4` |
| Clean version (no subtitles; branding + labels kept) | `Final/Pixel_EP10_The_Birth_Of_Three_Swimmers_CLEAN_no_subtitles.mp4` |
| English subtitles (SRT) | `Final/…en.srt`, `Subtitles/` |
| Cover image | `Final/Pixel_EP10_cover.png` |
| Final frame for EP.11 | `Continuity/EP10_END_FRAME.png` |
| Continuity document | `Continuity/EP10_TO_EP11_CONTINUITY.txt` |
| Character masters + specs | `Character_Master_Assets/{Robito,David,Lisa}/` |
| Model sheets, lineup | `Character_Master_Assets/Character_Reference_Sheets/` |
| Expression libraries + rig presets | `Character_Master_Assets/Expression_Library/` |
| Anatomy / tissue environments | `Biological_Environments/Anatomy/` |
| Original soundtrack | `Music/Tiny_Swimmers_Theme_EP10_Origin.wav` |
| Final mix + separate stems | `Audio_Mix/` (narration, music, sfx, ambience) |
| SFX cue sheet | `Sound_Effects/EP10_sfx_cue_sheet.json` |
| Original narration (untouched) | `Audio_Original/VOICE 01–07.mp3` |
| Narration word timestamps | `Subtitles/narration_word_timestamps.json` |

### Editable production project (`Project/`)
Everything is procedural Python (numpy / scipy / Pillow / ffmpeg), so every shot can be re-rendered:

- `core.py` – pixel grid, palette, Bayer quantisation, shaded primitives
- `characters.py` – **locked** ROBITO / DAVID / LISA rigs + expression system
- `env.py` – biological environment builders (testis cutaway, coiled tubules, tubule cross-section, epididymis)
- `scenes.py` – the 19 shots, synced to narration word timings
- `timeline.py` – narration placement (master timeline)
- `compose.py` – full-resolution text: branding, labels, subtitles, SRT
- `audio.py` – original score, SFX, side-chain mix, loudness/true-peak mastering
- `render.py` → `finalize.py` – parallel render, mux, cover
- `sheets.py`, `export_assets.py` – model sheets and master asset export

```bash
cd "Pixel EP10/Project"
python3 env.py && python3 sheets.py && python3 audio.py && python3 render.py --all && python3 finalize.py
```

### Narration timeline (original files, not edited, not time-stretched)
| File | Title | Duration | Starts at |
|---|---|---|---|
| VOICE 01 | The Hidden Beginning | 9.56 s | 0.25 s |
| VOICE 02 | The Factory of Life | 11.47 s | 10.00 s |
| VOICE 03 | The Transformation | 11.39 s | 21.60 s |
| VOICE 04 | Building a Swimmer | 11.23 s | 33.15 s |
| VOICE 05 | Meet Our Heroes | 13.79 s | 44.55 s |
| VOICE 06 | A New Beginning | 11.73 s | 58.50 s |
| VOICE 07 | The Next Adventure | 12.93 s | 70.40 s |
