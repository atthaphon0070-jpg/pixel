# BioPixel EP9: What Happens Inside Your Body After a Snake Bite?

**Final video:** `Final/Pixel_EP09_What_Happens_After_A_Snake_Bite.mp4`
(1080×1920, 30 fps, 57.6 s, H.264 + AAC 48 kHz, −14 LUFS, true peak ≤ −1.5 dBTP)

Other deliverables in `Final/`:
- a clean version without subtitles
- a cover image
- the opening frame and the closing frame

Subtitles are in `Subtitles/Pixel_EP09_English.srt`.

## How it was made

Everything is procedural and original. The pipeline uses no stock footage, no samples and no third-party art or music.

| Stage | Tooling |
|---|---|
| Narration | The 7 original files (`Audio/Narration_Original/VOICE 01–07.mp3`) are preserved untouched and used as-is (no regeneration, no time-stretch) |
| Transcription | Whisper `small.en` with word timestamps (`Subtitles/narration_transcript_words.json`) |
| Visuals | Python, NumPy and SciPy renderer. Organic implicit surfaces and height fields are lit with screen-space normals (wrapped-Lambert subsurface, Blinn specular, Fresnel rim, bloom, volumetric shafts, depth of field). Each frame is rendered on a 360×640 grid, ordered-dither quantised, then upscaled 3× nearest-neighbour. This gives consistent, crisp pixel density. |
| Text | Branding (`Bio Pixel` / `By Boxer`, fixed top-left), subtitles, labels and the safety message are set at full 1080×1920 resolution, so camera shake never moves them |
| Music | Original synthesized score, "Dark Cinematic Pixel Pulse": 125 BPM in D minor (i–VI–iv–V), with sub pulse, pads, a chiptune pulse-wave arpeggio and electronic percussion. It runs 30 bars = 57.6 s, so the loop closes on the bar. |
| Sound design | Synthesized from oscillators and filtered noise (`Audio_Mix/audio.py`) |
| Mix | Music bus has a 1.5–4 kHz presence dip and narration-driven ducking (30 ms attack, 350 ms release). Music sits about 18 dB under the voice during speech. Static gain plus a limiter brings the master to −14.2 LUFS with a −1.6 dBTP peak. |

### Narration timeline (the timing reference)

| # | Segment | Starts at | Length |
|---|---|---|---|
| 1 | The Bite | 0.45 s | 6.43 s |
| 2 | Venom Enters | 7.30 s | 4.83 s |
| 3 | First Damage | 13.10 s | 5.72 s |
| 4 | Blood Vessels | 20.10 s | 6.11 s |
| 5 | Tissue Breakdown | 28.40 s | 5.88 s |
| 6 | Inflammation | 36.60 s | 5.80 s |
| 7 | Medical Urgency | 45.40 s | 6.77 s |

### Scenes

1. **0–4.6 s, Strike.** Low-angle tracking through grass. The pit viper's defensive strike lands at 1.44 s, on a beat. The impact punch-in has a directional shake and motion trails, and the skin dents under the fang. A crash zoom then dives into the bite.
2. **4.6–12.4 s, Venom enters.** The camera tilts from the skin surface onto the cut face: epidermis, dermis (collagen, fibroblasts, vessels, nerve), adipose tissue, fascia and muscle. A replay of the fang deposits venom under the skin. The camera follows it into the spaces between cells.
3. **12.6–19.8 s, Cell damage.** PLA2 molecules reach a skeletal muscle fibre. An extreme zoom shows the phospholipid bilayer. Gradual hydrolysis releases fatty acids, the membrane becomes disordered, a local gap opens and ions flow in. The camera pulls back to a locally injured fibre with blebs and lost striations. Not every cell is damaged.
4. **19.8–28.2 s, Capillary damage.** Single-file biconcave RBCs (no nuclei) flow through the capillary. At molecular scale, SVMPs cleave the collagen-IV basement-membrane lattice. Back at tissue scale, the weakened wall opens locally, plasma leaks, three RBCs leave the vessel and oedema grows.
5. **28.2–36.2 s, Breakdown and spread** (marked "time compressed"). Damage follows the venom field across muscle, connective tissue and the capillary, with local haemorrhage and oedema shimmer. Venom molecules travel in the lymphatic and capillary flow.
6. **36.2–44.6 s, Inflammation.** Chemokine gradients form. Neutrophils roll, adhere and squeeze through the vessel wall into the tissue. A macrophage is present. Pain signals pulse along a sensory nerve, and swelling builds.
7. **44.6–55.0 s, Medical urgency.** A reverse zoom runs from cells to tissue to skin to the whole leg. Swelling and bruising grow (time compressed). The person keeps still while a gloved helper assists. In the clinic, antivenom is infused. Symbolic IgG antibodies bind and neutralise toxins while the existing damage stays. On screen: "KEEP STILL. SEEK EMERGENCY CARE." and "DO NOT CUT OR SUCK THE WOUND."
8. **55.0–57.6 s, Loop.** Vertical organic fibres match-cut into grass blades. The forest shot is rendered at times −2.0…0 s, so the last frame flows into the first. The music bar phase also matches across the loop.

## Reusable asset library (`Assets/biopixel/`)

| Module | Contents |
|---|---|
| `core.py` | Noise, Voronoi cells, camera, height-field shading, bloom, god rays, DOF, zoom blur, ordered-dither pixel pass |
| `anatomy.py` | Human lower leg with shin/calf profile and subsurface skin, trail shoe, pit viper (scaled tube body, articulated jaw, folding fangs), forest ground and grass |
| `tissue.py` | Layered skin cross-section, venom plume and particle system |
| `cells.py` | ECM backdrop, collagen fibres, skeletal muscle fibre with an injury model, fibroblast, RBC (Evans–Fung biconcave profile), neutrophil, macrophage, metaball proteins |
| `vessels.py` | Capillary or venule with endothelium, basement membrane, RBC flow and a localised wall-injury model |
| `molecules.py` | Phospholipid bilayer with PLA2 hydrolysis, collagen-IV mesh with cleavage, IgG antibody |

Scene code and camera moves live in `Animation/` (`scene_*.py`, `render.py`, `preview.py`). The other asset folders listed in the brief (Snake_Model, Skin_Tissue and so on) are represented by these modules rather than separate binary files.

## Rebuilding

```bash
cd "Pixel EP9/Animation"
python3 render.py frames /tmp/frames          # internal frames (4 workers)
python3 render.py compose /tmp/frames out.mp4 # 1080x1920 with overlays
python3 render.py compose /tmp/frames clean.mp4 --clean
python3 render.py srt ../Subtitles/Pixel_EP09_English.srt
python3 ../Audio_Mix/audio.py /tmp/audio      # narration/music/sfx stems + premaster
```

Requires numpy, scipy, Pillow and ffmpeg.

## Scientific notes

- The visualised mechanisms (PLA2 myotoxicity and SVMP basement-membrane degradation) represent one selected tissue-damaging viper venom profile. On-screen text says "Effects vary by species, dose & bite site."
- Venom colouring and the internal lighting are artistic visualisation aids. They are not literal appearances.
- The pathological processes are time compressed and labelled as such.
- Antivenom is shown neutralising toxins, with the note "it cannot undo existing damage".
- First aid shown: keep still and seek emergency care. There are no tourniquets, no ice, no cutting or sucking, and no attempt to catch the snake.
