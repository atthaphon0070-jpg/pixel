# Bio Pixel EP4: Why Does Hitting Your Funny Bone Feel Like an Electric Shock?

A 9:16 cinematic pixel-art science short, 1080×1920, 30 fps, 71.0 s, H.264 + AAC.

## Deliverables (`Final/`)

| File | What it is |
|---|---|
| `Pixel_EP04_Why_Does_Hitting_Your_Funny_Bone_Hurt.mp4` | Final video with burned-in English subtitles |
| `Pixel_EP04_..._Clean_No_Subtitles.mp4` | Same video without subtitles (branding and labels kept) |
| `Pixel_EP04_..._English.srt` | English subtitles |
| `..._Cover.png` | Cover image (x-ray reveal of the ulnar nerve) |
| `..._Opening_Frame.png` / `..._Closing_Frame.png` | First and last frames (they match, so the video loops) |
| `QC_report.json` | Automated checks: duration, format, black/frozen frames, loudness |

## Narration

The seven original files are in `Assets/Narration/` and are unmodified. In the mix they only get an overall gain change from loudness normalisation.

| # | Starts at | Length | Text |
|---|---|---|---|
| 01 | 0.60 s | 7.39 s | One accidental hit to your elbow and suddenly it feels like electricity is shooting through your entire arm, but why? |
| 02 | 8.45 s | 8.83 s | Despite its name, the funny bone isn't actually a bone. It's where a major nerve called the ulnar nerve passes close to the surface of your elbow. |
| 03 | 17.75 s | 9.09 s | Unlike nerves protected by layers of muscle and fat, this part of the ulnar nerve has very little cushioning. A sudden impact can compress it against the bone. |
| 04 | 27.30 s | 9.80 s | That pressure triggers abnormal electrical signals inside the nerve. Your brain interprets these signals as a sudden shock, tingling, or even a burning sensation. |
| 05 | 37.55 s | 8.20 s | The ulnar nerve also carries sensation from your little finger and part of your ring finger. That's why hitting your elbow can make those fingers tingle. |
| 06 | 46.20 s | 10.11 s | With a minor bump, the irritation usually settles quickly. As nerve activity returns to normal, that strange electric sensation gradually fades away. |
| 07 | 56.75 s | 10.61 s | But if numbness, weakness, or pain continues, get it checked. Sometimes one tiny impact reveals just how sensitive your nervous system really is. |

The narration was transcribed with Whisper (small) to get word timestamps, which drive the subtitle timing and the visual sync (`Subtitles/narration_words.json`). Whisper heard "owner nerve" in VOICE 03; the subtitles use "ulnar nerve".

## Storyboard as built

| Time | Scene | Main sync points |
|---|---|---|
| 0.0–2.5 | **Accident.** The arm is already reaching for the mug. The inner-back of the elbow hits the wooden table edge at **1.32 s**, on the word "hit". The hit plays in real time with a localized flash, pixel shockwave, dust, a short vertical camera shake, a punch-in, a mug wobble and skin compression against the edge. The arm recoils and the other hand clutches the elbow. | "hit" 1.32 |
| 2.5–8.4 | Fast zoom into the collision point. The skin turns transparent and shows the **compressed ulnar nerve** under the medial epicondyle. Pulses shoot up and down the whole arm, then the skin comes back. | "electricity… shooting" |
| 8.4–17.7 | **Layered cutaway** with dithered pixel peels: skin → subcutaneous fat → muscles → bones. The FUNNY BONE label moves from the skin to the nerve. MEDIAL EPICONDYLE and ULNAR NERVE labels, plus a depth bracket showing how close the nerve sits to the surface. | "funny bone" 9.7, "ulnar nerve" 14.0 |
| 17.7–27.3 | **Compression.** The camera tracks the nerve from the well-padded upper arm (MUSCLE + FAT) down to the elbow (LITTLE CUSHIONING). A ghost table edge hits at **24.3 s**: soft tissue compresses, the nerve flattens against the intact epicondyle, ripples and force arrows appear, then the nerve springs back. | "sudden impact" 24.3 |
| 27.3–37.5 | **Inside the nerve.** A 3D ray-traced dive: the cut face of the nerve shows epineurium, fat cells and fascicles. The camera then flies inside a fascicle between myelinated axons, with nodes of Ranvier and saltatory amber/cyan pulses. Pulses peak on "shock", turn rapid on "tingling" and shift warmer on "burning". | "shock" 33.6 |
| 37.5–46.2 | **Elbow to fingers.** A semi-transparent body view. Signals travel from the elbow up the ulnar nerve and spinal cord to the brain. The highlight covers the **whole little finger and the ulnar half of the ring finger** (plus a faint ulnar palm strip). | "little finger" 40.1, "ring finger" 41.6, "tingle" 44.6 |
| 46.2–56.7 | **Sensation fades.** The ghost table edge pulls away and the nerve returns to round. The palette moves from orange/crimson to teal and gold. The fiber fly-through calms down, then the tingling on the hand fades. | "returns to normal", "fades away" |
| 56.7–61.3 | **Recovery.** The fingers flex gently, with soft teal feedback rings. Medical note: "Persistent numbness, weakness, or pain? Get it checked." | "get it checked" 60.4 |
| 61.3–71.0 | **Loop return.** Reverse zoom out through the fibers, the nerve cross-section, the nerve, muscles and fat, skin, and the room. It ends on the opening composition with the arm moving the same way, so the last frame runs into the first. | |

## Anatomy notes

* The view is a medial view of the flexed right elbow. The ulnar nerve runs behind the humerus in the upper arm, passes **behind the medial epicondyle** (cubital tunnel, between the epicondyle and the olecranon), then runs along the ulna into the hand.
* The injury shown is a minor irritation. No fractures, bleeding or nerve damage appear, and the nerve never ruptures. It is only compressed for a moment and then recovers.
* Pulses are an artistic stand-in for neural impulses. They are not sparks, and there are no blood cells inside axons.

## Production method

All visuals are original and generated procedurally in Python/numpy (`Animation/src/`):

* `engine.py`: rasteriser that draws signed-distance shapes, cylinder and sphere shading, noise and Voronoi textures, bloom and ordered-dither posterisation. Each frame is drawn at 360×640 and upscaled ×3 with nearest neighbour. Zooms re-draw at that same canvas size, so **the pixel scale never changes**.
* `world_arm.py`: room, table, mug, the arm in motion, and layered elbow anatomy (skin, fat, muscles, humerus/ulna/radius, medial epicondyle, olecranon, ulnar nerve), all in shared coordinates.
* `world_micro.py`: analytic 3D ray tracing of the nerve's cut face and the fascicle fly-through.
* `world_body.py`, `world_hand.py`: body nerve map and the top-down hand.
* `timeline.py`: the director, with keyframed cameras, layer reveals, pulses, pixel-dissolve transitions and labels.
* `overlay.py`: branding, labels and subtitles at full resolution.
* `audio.py`: synthesized sound effects (wood impact, ceramic clink, nerve sting, whooshes, neural ticks, ambiences) and the music bed, with ducking under the narration. Loudness is normalised to −14 LUFS / −1.5 dBTP.
* `render.py`: parallel renderer. `finalize.py`: mux, still frames and QC.

Re-render from `Animation/src/`:

```bash
python3 audio.py
```

```bash
python3 render.py video
```

```bash
python3 finalize.py
```

Needs `numpy`, `scipy`, `Pillow` and `ffmpeg`. A full render takes about 10–15 minutes on 4 cores.
