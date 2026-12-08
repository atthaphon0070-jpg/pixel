# BioPixel by Boxer — EP.20 "The Forbidden Jungle" (BioPixel 4.2)

**Final:** `Final/Pixel_EP20_The_Forbidden_Jungle.mp4`. It is 1080×1920, 30 fps, H.264 + AAC, 55.6 s, with burned-in English subtitles.
Also in `Final/`: a clean copy with no subtitles (it keeps the branding) and `Pixel_EP20_The_Forbidden_Jungle.en.srt`.

## Source audio
- `Audio_Original/EP20_Narration.mp3` is an untouched copy of the supplied file (`piexl.20.mp3`). It runs 54.36 s.
- Transcribed offline with Vosk (small-en-us). The word timings are in `EP20_Narration_words_vosk.json`.
- The recording has one line the script didn't list: **"Giant black trees surround him."** (3.45–5.67 s). It stays in, with its own low-angle shot.
- Every shot is timed to the measured word timings (see `Project/scenes.py`, `SHOTS`).

## Master timeline
| Time (s) | Shot | Line |
|---|---|---|
| 0.00–1.82 | Droplet lands on the neutral lower-abdomen/mons crop (navel for orientation, genitals out of frame), then a crash zoom | The little swimmer crash-lands… |
| 1.82–3.45 | The jungle appears; the droplet bursts and the hero tumbles out, dizzy | …in a mysterious jungle. |
| 3.45–5.95 | Low-angle shot of hairs towering like trees | Giant black trees surround him. |
| 5.95–8.40 | Hero close-up | "Wait… where am I?" |
| 8.40–14.00 | A rod bacterium peeks out and hops over, then the welcome close-up | "Welcome to the pubic hair jungle!" |
| 14.00–16.35 | Deadpan close-up | "Oh. That's unfortunate." |
| 16.35–20.80 | Tremors, passing shadow, bacteria freeze and scatter | Suddenly, the ground shakes… |
| 20.80–24.88 | Claws grip a hair shaft, eyes glow, the louse lands (boss reveal) | A gigantic crab-like monster… |
| 24.88–26.45 | Small "PUBIC LOUSE" name card | A pubic louse! |
| 26.45–30.15 | Louse clinging between hair shafts, then a close-up | …cling to hair and feed on human blood. |
| 30.15–32.85 | Scream close-up | "WHY DOES EVERYTHING HERE LOOK TERRIFYING?!" |
| 32.85–39.10 | Side-scrolling chase: claw dodge → sticky swamp → near-miss escape | The little swimmer dodges… |
| 39.10–40.50 | False victory in a calm clearing | "I'M ALIVE!" |
| 40.50–45.72 | Shadow and wind, a white wall descends, the tissue is revealed | But suddenly… It's a tissue! |
| 45.72–48.30 | White tsunami wipe, tumble, rapid zoom-out | The entire jungle seems to disappear… |
| 48.30–50.98 | Tissue ball thrown into a trash can (clang) | …thrown into a trash can. |
| 50.98–55.60 | Hero stuck in the tissue inside the bin; a last tissue bonks him | "Great. I survived the monster just to become garbage." |

## Audio
- **Music and sound effects:** synthesized from scratch in `Project/audio.py`. There is no third-party or copyrighted audio. Separate stems are in `Music/`, `Sound_Effects/` and `Audio_Mix/`.
- **Ducking:** while the narrator speaks, the music sits about 16.8 dB below the narration (see `Audio_Mix/mix_report.json`).
- **Master:** −14.2 LUFS integrated, −4.0 dBTP true peak.

## Rebuild
```bash
cd "Pixel EP20/Project"
python3 audio.py
python3 render.py
```
Mastering and muxing use ffmpeg. The exact commands are in the session notes: +7.85 dB gain with `alimiter` at 0.84, then AAC 192k.
Requirements: Python 3 with numpy, Pillow and scipy, plus ffmpeg.

## Science notes
- The resident bacteria are friendly and only loosely based on Corynebacterium- and Staphylococcus-like shapes.
- The louse clings to hair. The chase is fiction: lice don't hunt sperm, and not everyone has them.

## Limitations
- No EP.14–19 style references were available in this repository. The hero was built from the written character lock (pearl-white oval head, big eyes, blue-gray shading, flexible tail) and may differ in small details from earlier episodes.
