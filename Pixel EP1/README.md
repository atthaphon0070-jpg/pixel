# Pixel EP1 — What Happens When You Burn Your Finger?

9:16 · 1080×1920 · 30 fps · 75.6 s · H.264 + AAC 48 kHz · −14.1 LUFS / −1.0 dBTP · seamless loop

## Final/
| File | |
|---|---|
| `Pixel_EP01_What_Happens_When_You_Burn_Your_Finger.mp4` | Final video with burned-in English subtitles |
| `Pixel_EP01_What_Happens_When_You_Burn_Your_Finger_CLEAN_no_subtitles.mp4` | Clean version (scientific labels kept, no subtitles) |
| `Pixel_EP01_English.srt` | Subtitle file |
| `opening_frame.png`, `closing_frame.png`, `cover.png` | Stills |

## Narration timeline (master seconds)
| File | Duration | Placed | Scene |
|---|---|---|---|
| VOICE FILE 1 | 10.27 | 0.35 | Flame → entering the skin |
| VOICE FILE 2 | 9.87 | 10.90 | Thermal cell damage |
| VOICE FILE 3 | 8.36 | 21.10 | Pain receptors → nerve → brain |
| VOICE FILE 4 | 9.09 | 29.80 | Alarm system / spinal reflex |
| VOICE FILE 5 | 9.48 | 39.20 | Blister formation |
| VOICE FILE 6 | 10.61 | 49.00 | Microscopic repair |
| VOICE FILE 7 | 14.45 | 59.90 | Time-lapse healing → return to candle |

## Editable production project (`Animation/`)
Procedural pixel-art engine in Python/NumPy, rendered at 360×640 and upscaled ×3 with nearest-neighbour,
so the pixel grid stays stable. Bloom, labels and subtitles are added at full resolution.
- `biopixel/candle.py`: fingertip and candle world. All motion repeats exactly over the film length, so the last frame flows into the first.
- `biopixel/tissue.py`: skin cross-section (epidermis, dermis, capillaries, nerves, blister, immune cells, mitosis)
- `biopixel/nervous.py`: brain, spinal cord, reflex arc, with a live fingertip inset
- `biopixel/timeline.py`: camera keys, biology state curves and transitions, all tied to the narration
- `biopixel/subs.py`: subtitles from the word-level transcript, plus labels and banners
- `render.py`: `python3 render.py stills 12.5 40` for previews; `python3 render.py video` for the full render (Render/)
- `sound.py`: synthesises all sound design and score, mixes and ducks under the narration, and loudness-normalises (Sound_Effects/)

Mux: `ffmpeg -i Render/video_subtitled.mp4 -i Sound_Effects/mix_master_48k.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k Final/....mp4`
(the delivered files were re-encoded two-pass at 8.5 Mbps to stay under GitHub's file size limit).

Requirements: python3, numpy, scipy, pillow, opencv-python-headless, pyloudnorm, ffmpeg.
