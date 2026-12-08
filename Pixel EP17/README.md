# BioPixel by Boxer: EP.17 "The Great Escape" (BioPixel 4.2 short)

**Final:** `Final/Pixel_EP17_The_Great_Escape.mp4`, 1080×1920, 30 fps, H.264 + AAC, 53.0 s, burned-in English subtitles, -14.3 LUFS / -1.3 dBTP.
**Clean (no subtitles):** `Final/Pixel_EP17_The_Great_Escape_CLEAN_no_subtitles.mp4`
**Subtitles:** `Subtitles/Pixel_EP17_The_Great_Escape.en.srt`

## Narration (master timeline)
- Source: `Audio_Original/EP17_Narration.mp3`, an unmodified copy of the supplied `piexl.17.mp3`. It is 52.04 s long and has all 19 scripted sentences in the scripted order.
- Timings were measured with silence detection and offline speech alignment (PocketSphinx). They are in `Project/timeline.py`.
- The narration is not regenerated, cut or time-stretched. The narration stem matches the source sample for sample (correlation 1.0). The mix only adds gain and a peak limiter during mastering.

## Rebuild
```bash
Project/build.sh
```
`render.py` draws the picture on a 360×640 pixel canvas, scales it 3× with integer nearest-neighbour scaling, then adds the branding and subtitles. `audio.py` writes the original chiptune score, the sound effects and the ambience, ducks them under the narration and masters the mix. `export_assets.py` writes the SRT, sprite sheets and anatomy assets.

## Audio stems
`Audio_Mix/stems/{narration,music,sfx,ambience}.flac`. While the narrator speaks, the music sits about 16.7 dB below the narration.

## Assets
- `White_Swimmer/`: hero expression sheet (13 expressions, mouth closed and talking) and an 8-frame swim cycle
- `Condom_Environment/`, `Female_Anatomy/` (route diagram and route minimap), `Golden_Egg/`, `Pregnancy_Test/`, `Supporting_Swimmers/`: key stills

## Limitations
- The repository had no Pixel EP14, EP15, EP16 or Movie EP01 assets. The white hero, every environment and the music were built from scratch to match the written style lock. They could not be checked against the earlier episodes.
- All music and sound effects are synthesized in code, with no samples or licensed tracks.
- The science notes follow standard reproductive-health facts. No external sources were fetched in this session, and the video gives no numerical risk figures.
