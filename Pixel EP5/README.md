# Bio Pixel EP5 — What Happens When a Splinter Gets Under Your Skin?

BioPixel 2.0 — Cinematic Living Anatomy. 9:16, 1080×1920, 30 fps, H.264 + AAC, **58.0 s** (29 bars at 120 BPM, so the video and the music loop cleanly).

## Deliverables

| File | What it is |
|---|---|
| `Final/Pixel_EP05_What_Happens_When_A_Splinter_Gets_Under_Your_Skin.mp4` | Final video with subtitles and branding |
| `Final/Pixel_EP05_..._CLEAN_no_subtitles.mp4` | Same video without subtitles (branding kept) |
| `Final/Pixel_EP05_cover.png` | Cover image |
| `Subtitles/*.en.srt` | English subtitles |
| `Subtitles/narration_transcript.txt` | Transcript, measured durations and timeline placement |
| `Audio_Mix/mix_master.wav` | Final mix (−14 LUFS integrated, ≤ −1 dBTP) |
| `Audio_Mix/stem_*.wav` | Separate narration, music, impact SFX, microscopic SFX and ambience stems (as balanced in the mix) |
| `Audio_Mix/music_full_unducked.wav` | Full score without ducking |
| `Cell_Characters/` | Reusable cell character sheet + 65 transparent sprites (7 cell types × 9 expressions, bacterium, debris) |
| `Anatomy/` | Reference renders of the organic hand model |
| `Narration_Original/` | The seven original narration files, untouched |
| `Animation/src/` | The editable production project (everything is procedural Python) |

## Narration (the timing reference)

| File | Duration | Placed at |
|---|---|---|
| VOICE 01 | 6.03 s | 1.80 s |
| VOICE 02 | 6.43 s | 8.00 s |
| VOICE 03 | 4.52 s | 15.50 s |
| VOICE 04 | 5.80 s | 20.60 s |
| VOICE 05 | 6.11 s | 29.00 s |
| VOICE 06 | 6.92 s | 38.00 s |
| VOICE 07 | 6.84 s | 46.50 s |

The files are not cut, sped up or re-synthesised. Total speech is 42.7 s, so it fits in 58 s with room for the hook and the loop.

The transcript was made offline, because the network blocks downloads of the Whisper models. An offline recognizer did a first pass, then grammar-constrained alignment chose between candidate wordings for each unclear word. Two spots are close calls and are worth a quick listen: "**But the** wooden splinter" (the recognizer scored "the" and "that" almost equally) and "Your microscopic repair team **gets to work**".

## How it was made

- **Hand:** a continuous 3D signed-distance model, ray-marched. Each phalanx is a round cone, and every part is joined with smooth-minimum blending, so there are no seams, gaps or mechanical joints. It has five fingers, nails on the distal segments, and knuckle folds only on the dorsal side. The render is mapped through fixed pixel-art palettes with ordered dithering.
- **Cells:** a procedural cross-section of skin: stratum corneum, epidermis, basement membrane, dermis with collagen, a capillary, a venule and a sensory nerve with free endings. Expressive cell characters are drawn as crisp polygons on a native 360×640 canvas, then upscaled 3× with nearest-neighbour. This keeps the pixel density the same in every shot.
- **Science choices:** no infection is shown and there is no magical dissolving. Bacteria are cleared, and macrophages engulf debris. Damaged cells break down; they never come back to life. Repair happens through division and migration of surviving neighbours, under a "DAYS LATER" time-lapse. Removal shows tweezers on an exposed end, pulled along the entry axis. The narration covers deep splinters needing medical care.
- **Music:** an original synthesised cinematic-chiptune score at 120 BPM: pulse arps, saw bass, pads, FM bells and synth drums, with no samples and no vocals. The splinter hit lands on a bass impact at 1.5 s. The extraction accent is at 41.0 s, on the beat and inside the narration pause after "tweezers". The score ends on an E chord that resolves into the opening A minor, and its decay tail is folded onto the start so the loop is seamless.
- **Mix:** narration, music and SFX are kept on separate buses. The music sits about 15 dB under the voice, ducks another 5 dB during speech (30 ms attack, 350 ms release) and gets an extra −4 dB dip at 1.5–4 kHz while someone is speaking. It is never muted. Final loudness is −14 LUFS with a −1.6 dBFS limiter ceiling.

## Rebuild

```bash
cd "Pixel EP5/Animation/src"
python3 audio.py ../../Narration_Original ../../Audio_Mix
python3 render_frames.py /path/to/frames
python3 compose.py /path/to/frames ../../Audio_Mix/mix_master.wav ../../Final/out.mp4
```

You need Python 3 with numpy, scipy, Pillow and pyloudnorm, plus ffmpeg.
