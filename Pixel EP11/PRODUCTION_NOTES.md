# BioPixel by Boxer — EP.11 "The Wrong Destination"

**Final:** `Final/Pixel_EP11_The_Wrong_Destination.mp4` — 1080×1920, 30 fps, H.264 High + AAC 48 kHz, **76.0 s**
(narration 71.8 s + 4.2 s silent emotional pull-back and fade).

## Deliverables
| File | |
|---|---|
| `Final/Pixel_EP11_The_Wrong_Destination.mp4` | Final video with subtitles |
| `Final/Pixel_EP11_The_Wrong_Destination_CLEAN_no_subtitles.mp4` | Clean version (branding + science labels kept) |
| `Final/…en.srt`, `Subtitles/…en.srt` | English subtitles |
| `Final/Pixel_EP11_Cover.png` | Cover ("They made it!" triumph frame) |
| `Final/Pixel_EP11_Final_Emotional_Still.png` | Lisa between Robito and David, ending |
| `Audio_Mix/stem_narration.wav`, `stem_music.wav`, `stem_sfx.wav` | Mix stems (as mixed, ducked) |
| `Audio_Mix/EP11_Mix_master.wav` | Master (-15.5 LUFS integrated, -1.5 dBTP) |
| `Music/EP11_Score.wav`, `Sound_Effects/EP11_SFX.wav` | Raw score / SFX (original, synthesized) |
| `Audio_Original/` | Untouched narration file |

## Narration (single file, unmodified)
Transcribed with Whisper (`Subtitles/transcript_whisper_raw.json`). Spelling fixed in subtitles only:
"Rubito" → **Robito**, "vast deferens" → **vas deferens**. No timing conflict: the narration fits the 70–85 s target.

## Shot list (timed to the narration)
| Time | Shot |
|---|---|
| 0.00–2.55 | Hook: tunnel fly-through, trio already in motion ("Today is the big day!") |
| 2.55–4.75 | Quick close-ups on each name: Robito / David / Lisa |
| 4.75–7.85 | Environmental reveal: vast tunnel with crowds of swimmers |
| 7.85–14.60 | Vas deferens: peristaltic wall contractions, label |
| 14.60–17.00 | Pressure surge |
| 17.00–18.95 | David spins out |
| 18.95–20.95 | Robito holds course (determined close-up) |
| 20.95–24.25 | Lisa falls behind; friends come back for her (teamwork) |
| 24.25–27.80 | Seminal vesicle + prostate fluids join (labels) |
| 27.80–30.70 | Trio in the pearly, golden mixed fluid |
| 30.70–35.45 | Final passage accelerates; bright light appears |
| 35.45–37.90 | "They made it!" triumph close-up (false victory) |
| 37.90–39.95 | Into the light; whiteout |
| **39.95** | **Hard cut + music drop**: trio in a droplet on cold ceramic |
| 39.95–46.75 | "Wait…", "Where's the egg?", other swimmers drain away |
| 46.75–50.30 | Camera rises: tiles, grout, drain, bath mat ("bathroom floor!") |
| 50.30–57.30 | Realization close-ups: Robito's smile fades, David dejected, Lisa's restrained sadness |
| 57.30–63.90 | Science: droplet slowly dries and shrinks; trio huddle close |
| 63.90–71.60 | Lisa as the emotional centre; friends lean in; a tiny smile; eyes close together |
| 71.60–76.00 | Slow pull-back to a tiny glint on a large floor; fade. Complete ending. |

The owner is never shown. No anatomy beyond internal passages, and no explicit content.

## Rebuild
```
cd "Pixel EP11/Source"
python3 render.py      # low-res pixel frames -> Render/frames (2 min, 4 cores)
python3 audio.py       # score, SFX, stems, premaster
# master: see ffmpeg alimiter+loudnorm in notes below
python3 compose.py     # upscale 3x, branding, labels, subtitles, encode both MP4s
```
Mastering: `ffmpeg -i Audio_Mix/EP11_Mix_premaster.wav -af "alimiter=limit=0.6:attack=3:release=60:level=disabled,loudnorm=I=-14:TP=-1.5:LRA=11" Audio_Mix/EP11_Mix_master.wav`, then AAC to `EP11_Mix_master.m4a`.

Requirements: Python 3, numpy, scipy, Pillow, ffmpeg, Inter font.
