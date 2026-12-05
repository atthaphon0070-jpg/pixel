# BioPixel by Boxer — EP.12 "The Wrong Tunnel"

**Final:** `Final/Pixel_EP12_The_Wrong_Tunnel.mp4` — 1080×1920, 30 fps, H.264 High + AAC 256k, 83.4 s, burned-in English subtitles.
Also: `Final/Pixel_EP12_The_Wrong_Tunnel_CLEAN_no_subtitles.mp4`, `Final/Pixel_EP12_Cover.png`,
`Subtitles/Pixel_EP12_The_Wrong_Tunnel.en.srt`, stems in `Audio_Mix/stems/`.

## Audio-driven timeline
- Original narration: `Audio_Original/Pixel_EP12.mp3` (82.13 s, untouched). It was transcribed with word timestamps
  (`Subtitles/transcript_words.json`), and every shot boundary in `Source/ep12.py` (`SHOTS`) is anchored to them.
- Lip sync: only the current speaker's mouth moves, driven by the narration's RMS envelope inside that line's window
  (`SPEAK` table): Mr. Poop 42.2–44.3, 68.2, 70.1–71.2 · David 46.8–49.1 · Robito 51.6–52.8 · Lisa 55.5–58.8.
- Music stops completely from 44.35 to 44.85 s for the reveal beat.

## Mix
Narration plus an original synthesised score (no samples, no licensed melodies), SFX, transitions and ambience.
Music is side-chain ducked (30 ms attack, 350 ms release) and sits 15–18 dB under speech.
Master: −14.1 LUFS integrated, −1.6 dBTP.

## Rebuild
```
cd Source && python3 audio.py && python3 render.py 4 && ./assemble.sh && python3 deliverables.py
```
(`assemble.sh` does a quick master. The delivered files were re-encoded two-pass at 7.6 Mb/s to stay under 100 MB.)

## Source (editable project)
`bp_core.py` (canvas/post), `bp_chars.py` (ROBITO/DAVID/LISA rigs + MR_POOP_MASTER), `bp_env.py` (environments A–E),
`bp_humans.py` (finale rig), `ep12.py` (shots, subtitles, compositing), `audio.py`, `render.py`, `deliverables.py`.

## Limitations
- No EP.10/EP.11 assets were in the repository, so the characters were rebuilt from the written character specs.
- Rendered as procedural pixel art on a 540×960 native canvas with 2× integer pixels. No 2160×3840 master was made,
  because it would only be an upscale.
