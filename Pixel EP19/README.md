# BioPixel by Boxer — The Ant Abduction (BioPixel 4.2)

**Final:** `Final/Pixel_EP19_The_Ant_Abduction.mp4`, 1080×1920, 30 fps, H.264 + AAC, **54.80 s**. Also in `Final/`: a clean version without subtitles.

## Source audio
- `Audio_Original/EP19_Narration.mp3`: a byte-identical copy of the upload (SHA-256 `980ecaea…0d47`). It is never re-encoded in place.
- Duration 53.16 s, within the 60 s limit. Transcribed offline (pocketsphinx). All 17 sentences match the script word for word, with no extra lines.
- In the mix the narration gets one uniform gain and a fast peak limiter for the loudness target. Nothing is cut, re-timed or regenerated.

## Master timeline (measured, N = narrator, H = hero)
| Time | Line | Shot |
|---|---|---|
| 00.00–03.01 | N The little swimmer blasts out and lands on a dining table. | 01 Flight + landing (lands 2.25 s) |
| 03.49–07.52 | N Boxes, food, crumbs... and a condom box nearby. | 02 Overhead pullback, push to the CONDOMS box |
| 08.09–10.74 | H Okay... this place keeps getting weirder. | 03 Close-up, box in background |
| 11.28–14.11 | N Suddenly, a line of ants stops and stares at him. | 04 Ant line stops ("!") and gathers |
| 14.70–16.99 | H Uh... why are they looking at me like that? | 05 Low-angle surround, creeping shadows |
| 17.52–20.36 | N In seconds, the ants grab him and drag him away. | 06 Grab (18.45) + haul |
| 20.76–22.21 | H HEY! THIS IS KIDNAPPING! | 07 Shout close-up, indifferent ants |
| 22.71–27.32 | N They pull him across the table, over the edge, and down into a dark underground nest. | 08 Table → edge drop → table leg → floor → baseboard entrance → iris |
| 27.76–32.82 | N Inside, he sees tunnels, food chambers, eggs, and endless marching ants. | 09 Crash zoom, colony cross-section (A–C) |
| 33.28–35.69 | H This is definitely not a rescue mission. | 10 Tunnel, defensive ants |
| 36.18–38.74 | N Then the ants carry him into a giant chamber. | 11 Chamber, queen only as shadow/silhouette |
| 39.17–40.72 | N At the center sits the queen. | 11 Reveal: gold rim light, abdomen → head move |
| 41.18 / 42.18 / 43.07 | N Huge. / Hungry. / Watching him. | 12 Wide / queen glare + mandibles / hero face |
| 44.30–45.57 | N The little swimmer gulps. | 13 Gulp, music near-silent |
| 46.04–48.00 | H Oh no... I'm the dinner. | 14 Defeated → eyes widen, tail curls |
| 48.48–50.95 | N The queen leans down and swallows him whole. | 15 Lean, escape attempt, snap at 49.92, silhouette cut |
| 51.47–53.16 | N Worst abduction ever. | 16 Colony resumes routine, sting, "A FICTIONAL MICRO-ADVENTURE" |

## Production notes
- **Rendering:** fully procedural pixel art on a 360×640 canvas, integer-scaled ×3 with no filtering. Sprites are drawn per frame at native pixel density, never by filtering CGI.
- **Lip sync:** the hero's mouth is driven by the narration's amplitude envelope during his five lines.
- **Audio:** the score is original chiptune at 140 BPM, generated in code. All SFX are synthesized. Music is ducked about 16 dB under speech. Master: −14.4 LUFS integrated, −1.0 dBTP. Stems are in `Audio_Mix/`.
- **Subtitles:** burned in at about 79% screen height. SRT in `Subtitles/`.
- **Rebuild:** `Project/build.sh`.

## Known limitations
- **No EP.14–18 assets were in this repository**, so nothing could be reused directly. The hero was rebuilt from the written character lock (pearl-white oval head, large eyes, small mouth, flexible tail, blue-gray shading). Compare against EP.18 before publishing, because proportions may differ slightly.
- The established BioPixel hero motif was not available, so a new original motif was written.
