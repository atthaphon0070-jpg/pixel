# BioPixel by Boxer — EP.16 "The Butt Pimple Disaster" (BioPixel 4.2 Short Cinematic)

## Deliverables
| File | What it is |
|---|---|
| `Final/Pixel_EP16_The_Butt_Pimple_Disaster.mp4` | Final video: 1080×1920, 30 fps, H.264 + AAC, burned-in English subtitles |
| `Final/Pixel_EP16_The_Butt_Pimple_Disaster_CLEAN_no_subtitles.mp4` | Same video without subtitles (branding, labels and notes stay) |
| `Subtitles/Pixel_EP16_The_Butt_Pimple_Disaster.en.srt` | English SRT, phrase-level, from the word alignment |
| `Audio_Mix/stem_*.flac` | Audio stems (narration, music, ambience, character FX, action FX, transition FX), ducked, before mastering |
| `Audio_Mix/final_mix.wav` | Mastered mix (-14.0 LUFS integrated, -1.4 dBTP peak) |
| `Audio_Mix/timeline.json` | Master timeline: every line with word timings |
| `Project/` | Editable production project (Python): `render_ep16.py` (scenes, camera, subtitles), `pixlib.py` (sprites), `envs.py` (environments), `audio_ep16.py` (score, sound design, mix), `export_assets.py` |
| `White_Swimmer/`, `Character_Expressions/`, `Bacteria_Assets/`, `White_Blood_Cells/`, `Hair_Follicle/`, `Skin_Surface/`, `Human_Anatomy/`, `Inflamed_Follicle_Environment/` | Reusable sprites and backgrounds at native pixel size, plus @3x previews |

## Narration (master timeline)
* Source: `Audio_Original/EP16_Narration.mp3`, an untouched copy of the uploaded file `piexl.16.mp3`. It runs 62.85 s, which is over the 60 s limit.
* How it was fitted: the 18 silent pauses between lines were each shortened by about 0.20 s (3.48 s in total). Every pause still lasts at least 0.22 s. Cuts fall only in silence, with 10 ms fades. No words were removed, the speed was not changed and nothing was regenerated. Speech now ends at 59.25 s and the video runs 59.80 s.
* Transcription was done offline with pocketsphinx, using forced alignment against the script. The recording follows the prompt's script, with these differences:
  * The recording says "Little swimmer looks around nervously." without "The".
  * The recording adds a spoken line, "Bacterium screams:", before "Incoming pressure!". The aligner could not tell "bacterium" from "bacteria" here; check this by ear.

## Rebuild
```
cd "Pixel EP16/Project"
python3 audio_ep16.py                      # stems + premaster
python3 render_ep16.py frames - | ffmpeg -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r 30 -i - -i ../Audio_Mix/final_mix.wav ...
python3 render_ep16.py frames - --clean    # version without subtitles
```

## Limitations
* The EP.14 and EP.15 reference files were not in the project, so the white swimmer was rebuilt from the written character lock: pearl-white oval head, large eyes, blue-grey shading, flexible tail. The pixel grid is 360×640 scaled ×3. Compare it with the earlier episodes before publishing.
