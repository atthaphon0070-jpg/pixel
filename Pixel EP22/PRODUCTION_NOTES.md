# BioPixel by Boxer — EP.22 "The Forbidden Drink" (BioPixel 4.4)

**Final:** `Final/Pixel_EP22_The_Forbidden_Drink.mp4` — 1080×1920, 30 fps, H.264 + AAC, 48.40 s
**Clean (no subtitles):** `Final/Pixel_EP22_The_Forbidden_Drink_CLEAN_no_subtitles.mp4`
**Subtitles:** `Subtitles/Pixel_EP22_The_Forbidden_Drink.en.srt`

## Narration (master timeline)
Source `Audio_Original/EP22_Narration.mp3` (byte-identical copy of the upload), 47.31 s. It was not regenerated, edited or time-stretched; only a linear gain is applied in the loudness normalisation.
Transcribed and force-aligned at word level (`Project/timeline_words.json`). The transcript matches the script word for word.

| Time (s) | Line | Speaker |
|---|---|---|
| 0.00–2.41 | The VIP party is getting wild! | Narrator |
| 2.72–6.28 | Suddenly, the little swimmer flies straight into a glass of beer. | Narrator |
| 6.42–8.29 | Whoa! Wrong glass, buddy! | Hero |
| 8.71–12.24 | He discovers a golden ocean filled with gigantic bubbles. | Narrator |
| 12.45–14.91 | Finally! A five-star resort! | Hero |
| 15.20–17.35 | A tiny yeast cell floats past him. | Narrator |
| 17.61–21.64 | During brewing, yeast converts sugar into alcohol and carbon dioxide. | Narrator |
| 21.85–23.91 / 24.10–25.00 | So you're responsible for this party? / Respect! | Hero |
| 25.28–28.60 | Suddenly, enormous bubbles launch him across the glass. | Narrator |
| 28.94–31.14 | Okay! Who turned on the jacuzzi?! | Hero |
| 31.45–34.11 | Then the entire world begins to tilt. | Narrator |
| 34.28–35.86 | Someone is drinking the beer! | Narrator |
| 36.02–37.97 | HEY! I HAVEN'T CHECKED OUT YET! | Hero |
| 38.25–41.98 | He gets swept into a gigantic mouth and disappears down the throat. | Narrator |
| 42.14–44.69 | Seriously? Another wrong entrance?! | Hero |
| 44.86–47.31 | Worst VIP experience ever. | Hero |

After the last word there is a 1.1 s comedic sting (descending "wah-wah") and the video ends at 48.40 s.

## Audio
- The score (disco chiptune, 124 BPM, A minor) and all sound effects are synthesized in `Project/audio.py`. No samples and no third-party music are used.
- The music is ducked from the narration envelope: about 16 dB under the voice during speech, with a short extra dip before key punchlines.
- Final mix: −14.0 LUFS integrated, −1.0 dBTP. Stems are in `Audio_Mix/`, `Music/` and `Sound_Effects/`.

## Rebuild
```
cd "Pixel EP22/Project"
python3 audio.py
python3 ep22.py render
```
Then mux `Render/*.mp4` with `Audio_Mix/EP22_final_mix.wav` (AAC). You can preview any moment with `python3 ep22.py still <seconds> out.png`.
Requires Python 3 with Pillow, NumPy, SciPy and soundfile, plus ffmpeg.

## Production notes / limitations
- **No EP.14–21 assets were present** in the repository or the upload, so nothing could be reused. The white swimmer, facial system, tail cycle and effects were rebuilt from the written appearance lock: pearl-white oval head, large eyes, small mouth, flexible tail, blue-grey shading. Compare him against the established sprite before publishing. `Facial_Expressions/` and `White_Swimmer/` hold the new library.
- Everything is drawn natively on a 360×640 canvas and scaled ×3 with nearest-neighbour. Camera zooms re-draw the geometry at native pixel density rather than scaling pixels up.
- Content: the droplet's origin is never shown. All guests are adult and non-explicit, with no brand logos and no real lyrics ("~ LA LA LA ~"). The yeast is drawn as a budding fungal cell. The fermentation panel is labelled "DURING BREWING". The swallow cutaway routes the liquid through the oral cavity, then the pharynx, then the esophagus (posterior), with the epiglottis sealing the trachea (anterior).

## Revision 2
- Guests: the men are shirtless in trousers, and the women wear a bra with high-waist trousers. Added shading, club rim light, collarbones, eye whites, brows, hair highlights, belts, sneakers and jewellery. Poses stay neutral (singing, dancing, laughing, drinking).
- Drinking fixed: the glass now tilts *toward* the guest's mouth (he faces left, so the glass rotates clockwise) and its rim meets his lips. His head tips back, the liquid pools at the rim, and his forearm has an outline so it reads against his bare chest. One shared `drink_pose()` drives the reveal and the swallow shots.
- Launch moment: the droplet now launches at 2.45 s, right after "wild!". A synthesized 1-second cartoon "ahh~" plays at the launch (stem `Sound_Effects/sfx_ahh.flac`). To remove it, run `EP22_NO_AHH=1 python3 audio.py` and re-mux.
