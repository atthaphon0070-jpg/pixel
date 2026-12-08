# BioPixel by Boxer — EP.18 "The Alien Abduction" (BioPixel 4.2)

**Final:** `Final/Pixel_EP18_The_Alien_Abduction.mp4`. It is 1080×1920 (9:16), 30 fps, H.264 + AAC 48 kHz, and runs 53.5 s, with English subtitles burned in.
**Clean version:** `Final/Pixel_EP18_The_Alien_Abduction_CLEAN_no_subtitles.mp4`
**Subtitles:** `Subtitles/Pixel_EP18_The_Alien_Abduction.en.srt`

## Source narration (master timeline)
- `Audio_Original/EP18_Narration.mp3`: a byte-identical copy of the supplied recording (51.49 s). It is never overwritten or regenerated.
- Each sentence was timed by silence detection plus speech recognition (Whisper small.en, run locally) and checked against the script. Every spoken line is present and matches the script. The recognizer heard "They're" as "There's".
- The timeline is in `Production/timeline.py`. The video is 51.49 s of narration plus a 2 s tail for the final caption and sting. There was no timing conflict, and no speed change or cut was needed.

## Production project (editable, fully procedural)
| File | Purpose |
|---|---|
| `Production/core.py` | Palettes (phases A–E), Bayer ordered dithering, pixel text, the white-swimmer sprite with 13 expressions, blink, eye tracking, mouth shapes, tail cycle, and sweat and tears |
| `Production/scenes.py` | All 10 scenes, the reverse crash-zoom chain (swimmer → pipette → ICSI field → dish/stage → lab), and camera-shake events |
| `Production/audio.py` | Original synthesized chiptune score, sound design, ducking, and stems |
| `Production/render.py` | Renders on a 360×640 canvas with 3× integer nearest-neighbour upscaling, adds branding and subtitles, masters to −14 LUFS / −1 dBTP, and muxes the MP4 |

Rebuild: `cd Production && python3 audio.py && python3 render.py`. Requires numpy, Pillow and ffmpeg.

## Audio
- Stems are in `Audio_Mix/stems/` (narration, music, ambience, sci-fi FX, action FX, character FX, lab ambience, transition FX). The mastered mix is `Audio_Mix/EP18_final_mix.wav`, and the unducked score is in `Music/`.
- The music is ducked about 15 dB whenever the narrator speaks; during speech it sits about 16 dB below the voice. The final master measures −14.1 LUFS integrated and −1.7 dBTP. A transparent peak limiter handles the last few dB of peaks.
- All music and sound effects were synthesized from scratch in code. No samples, licensed tracks, or copyrighted themes were used.

## Science notes (as depicted)
- The egg is held by a blunt holding pipette on the left, with its polar body at 12 o'clock. A bevelled injection pipette enters at 3 o'clock, carrying one sperm head-first. It passes the zona pellucida, indents the oolemma, releases the sperm into the cytoplasm, and withdraws.
- On the next day, fertilization is shown as two pronuclei with two polar bodies.
- The final caption reads "ICSI DOES NOT GUARANTEE FERTILIZATION."
- No pregnancy or baby is shown, and the sperm character fades away once inside the egg.
- The alien chase, tractor beam and the character's thoughts are presented only as the character's fictional point of view.

## Known limitations
- Assets from EP.14–17 and BioPixel Movie EP01 were not available in this workspace; the repository held only an empty README. The white swimmer, the golden egg and the chiptune motif were rebuilt from the written character and style lock, so they are close to the series style but may not be pixel-identical to the earlier episodes.
- There is no separate project file for an editing application such as After Effects or Premiere. The procedural Python project in `Production/` is the editable source.
