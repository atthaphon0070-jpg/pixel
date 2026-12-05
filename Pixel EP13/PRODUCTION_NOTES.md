# BioPixel by Boxer — EP.13 "Tiny Swimmers: The Eye Accident"

**Final:** `Final/Pixel_EP13_The_Eye_Accident.mp4` — 1080×1920, 30 fps, H.264 High + AAC 48 kHz, 76.4 s (2292 frames).
Clean version (branding only, no subtitles): `Final/Pixel_EP13_The_Eye_Accident_CLEAN_no_subtitles.mp4`.

## Pipeline (editable project in `Project/`)
| Step | Command (from `Project/`) | Output |
|---|---|---|
| Audio (score, SFX, ducked mix, stems, mouth envelope) | `python3 audio.py ..` | `Music/`, `Sound_Effects/`, `Audio_Mix/` |
| Frames → lossless 360×640 master | `python3 render.py ..` | `Render/EP13_pixel_master_360x640.mkv` (not committed — ~360 MB, rebuildable) |
| Subtitles + branding | `python3 subs.py ..` | `Subtitles/*.srt`, `*.ass` |
| Final encodes (3× nearest-neighbour upscale) | `./encode.sh ..` | `Final/*.mp4` |
| Stills / sprite libraries | `python3 export_assets.py ..` | asset folders, cover, loop frames |

Requires Python 3 with numpy, Pillow, scipy; ffmpeg with libass; Inter font.

## Audio
- Original narration `Audio_Original/EP13_Narration.mp3` is untouched (76.36 s, single file). Transcript with word timestamps: `Audio_Original/EP13_Narration_transcript.json` (the recogniser heard "Rubito"; subtitles use "Robito").
- Score: original chiptune at 131.94 BPM, exactly 42 bars so the music loops with the picture. Contains the new **Tiny Swimmers motif** (C–F–Dm–G, minor variant in the flood).
- Mix: music about 13 dB under speech, plus 5 dB of ducking while the narrator talks (30 ms attack, 350 ms release). Two-pass loudnorm gives −14.3 LUFS integrated with a −1.5 dBTP true peak.
- Character lines are spoken by the narrator in the original file; the matching character's mouth is driven by the narration envelope only inside those words: David 15.74–18.24 s, Robito 46.74–47.94 s, Lisa 49.78–51.70 s.

## Shot list (synced to narration)
0.0 airborne wide → 1.7 magnified droplet tracking (name tags) → 3.4 eyebrow impact at **4.5 s** → 5.6 inside droplet on brow → 9.2 eyebrow→eye route (front close-up) → 15.4 David "Wrong destination again!" → 18.7 head/bust silhouette → 20.8 labelled eye cross-section + crash zoom → 22.9 microscopic ocular surface → 25.6 nerve signal to brain → 27.6 wince/blink → 30.0 conjunctival vessels dilate → 33.1 red eye → 35.5 lacrimal gland/tears → 39.5 blink cross-section → 41.0 rapid blinking → 42.2 tear current → 44.5 flood, Robito/Lisa lines → 52.5 rinse demo (RINSE / DO NOT RUB) → 58.4 sperm cells vs *possible* pathogens → 62.8 seek medical advice (pain, redness, blurred vision) → 69.0 trio wrap-up → 73.6 reverse zoom back to the opening composition (seamless loop).

## Known limitations
- No EP10–12 character masters existed in this repository, so ROBITO / DAVID / LISA were rebuilt from the written specs (`Character_Assets/*_MASTER.png`).
- Runtime is 76.4 s, set by the narration: within the 90 s limit but 1.4 s over the 60–75 s target. No spoken content was cut.
- The video was checked frame by frame (contact sheets, the decoded final, loop-frame comparison). The audio was checked with loudness and level measurements; nobody has listened to it by ear yet.
