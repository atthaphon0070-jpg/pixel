# Pixel EP8 — Why Do Erections Happen? (BioPixel 2.0)

**Final video:** `Final/Pixel_EP08_Why_Do_Erections_Happen.mp4`
1080×1920 · 30 fps · 58.0 s (1740 frames) · H.264 + AAC 48 kHz stereo · English subtitles burned in.

## Deliverables
| File | What |
|---|---|
| `Final/Pixel_EP08_Why_Do_Erections_Happen.mp4` | Final episode with subtitles |
| `Final/Pixel_EP08_Why_Do_Erections_Happen_CLEAN_no_subtitles.mp4` | Same video without subtitles |
| `Final/Pixel_EP08_cover.png` | Educational cover image |
| `Subtitles/Pixel_EP08_Why_Do_Erections_Happen.en.srt` | English SRT |
| `Subtitles/Pixel_EP08_subtitles_burnin.ass` | Styled burn-in subtitles (79% height) |
| `Audio_Mix/EP08_narration.flac` | Original narration placed on the timeline (unchanged audio) |
| `Audio_Mix/EP08_music_ducked.flac`, `EP08_sfx_ducked.flac` | Ducked music / SFX+ambience buses as mixed |
| `Audio_Mix/EP08_final_mix.flac` | Mastered mix |
| `Music/EP08_music_loop.flac` + `stem_*.flac` | Original score (undducked, seamless 32-bar loop) + stems |
| `Sound_Effects/EP08_sfx.flac`, `Blood_Flow/EP08_bloodflow_ambience.flac` | SFX and blood-flow ambience buses |
| `Red_Blood_Cells/`, `Tissue_Models/`, `Neuron_Characters/`, `Molecular_Assets/` | Expression sheets + transparent reusable sprites |
| `Narration_Original/` | The seven original narration files, untouched |
| `Animation/src/`, `Audio_Mix/src/`, `build.sh` | Editable production project (rebuilds everything) |

Rebuild: `./build.sh` (Python 3 + numpy, Pillow, scipy, soundfile, pyloudnorm; ffmpeg with libass). Takes ~7 min on 4 cores.

## Narration (transcribed from the original files)
| File | Duration | Starts at | Text |
|---|---|---|---|
| VOICE 01 | 4.83 s | 0.30 | How does an erection happen? It all begins with a signal inside your nervous system. |
| VOICE 02 | 4.05 s | 5.90 | Sensory nerves can trigger an automatic response through the spinal cord. |
| VOICE 03 | 5.80 s | 11.30 | A chemical messenger called nitric oxide helps smooth muscles relax and blood vessels widen. |
| VOICE 04 | 5.33 s | 18.60 | Suddenly, more blood flows into special spongy tissue, causing it to expand. |
| VOICE 05 | 5.64 s | 31.10 | As the tissue expands, nearby veins become compressed, slowing the flow of blood out. |
| VOICE 06 | 5.80 s | 40.30 | When the signals decrease, blood gradually flows out and the tissue returns to its resting state. |
| VOICE 07 | 7.08 s | 49.25 | It's a natural body response that can even happen without sexual thoughts. Amazing teamwork between nerves and blood vessels. |

Total narration: 38.5 s, so it fits within 60 s with no audio edits.

## Scene timeline (locked to a 132.4 BPM, 32-bar grid)
| Time | Scene |
|---|---|
| 0.00–5.44 | **Signal hook.** Macro on the relaxed sponge tissue, a golden pulse races down a nerve, crash zoom and signal tracking, reveal of the RBC trio, comedic punch-in on the Nervous One. |
| 5.44–10.88 | **Nervous system.** The sensory neuron fires. The afferent signal reaches the sacral spinal cord (clinical cross-section). A dashed descending pathway from the brain shows that the brain can also be involved. The efferent signal returns, and the trio reacts. |
| 10.88–18.13 | **Open the gates.** A nerve terminal releases nitric oxide (NO), which diffuses into smooth muscle (cGMP ↑). The muscle cells relax, and the artery's cross-section widens. |
| 18.13–30.81 | **Blood cell rush.** Roller-coaster POV through the artery, whip pan to side tracking with branching vessels, the clumsy cell's spin-and-bump, a ride through filling cavernous spaces, then a rapid reverse zoom to the sponge expanding. |
| 30.81–39.88 | **Expansion.** Cross-section of erectile tissue: sinusoids expand and subtunical venules are compressed against the fibrous tunica (BLOOD IN / VEINS COMPRESSED / REDUCED BLOOD OUT), followed by a resting vs. expanded comparison. |
| 39.88–48.94 | **Back to normal.** Signals fade and the smooth muscle regains tone, so the artery narrows. Venules reopen and blood drains through the vein (teal palette). The sponge relaxes with a relieved sigh. |
| 48.94–56.55 | **Scientific reveal.** One connected circuit: brain ⇢ spinal cord ⇢ nerve ⇢ NO ⇢ relaxed artery ⇢ tissue ⇢ vein. On screen: "Neurovascular response — a body reflex, not a sign of desire or consent". |
| 56.55–58.00 | **Seamless loop.** Rapid reverse zoom into the exact opening composition. The last frame differs from frame 0 by about 1.8/255 on average. |

## QC results (measured on the final file)
- Duration 58.000 s, 1740 frames, 1080×1920, 30 fps.
- Loudness −14.1 LUFS integrated, true peak −4.6 dBTP (stereo), LRA 1.9 LU.
- Music sits about 16 dB below the narration during speech (ducking with ~30 ms attack and ~380 ms release, plus a −4.5 dB EQ dip at 2.5 kHz). In the 1.5–4 kHz speech band, the voice is 12.5 dB above the whole music, SFX and ambience bed.
- No black frames and no frozen frames (ffmpeg `blackdetect` / `freezedetect`).
- The branding "Bio Pixel / By Boxer" is drawn after the camera and transitions, so it never shakes.

## Notes / limitations
- No earlier BioPixel episodes or assets were in this repository, so every character and asset was built new for this episode and saved for reuse.
- The visuals are procedural 2.5D. Smooth organic curves and blobs with layered parallax are rendered through a 360×640 pixel pipeline, upscaled ×3 with ordered dithering. No 3D package (Blender) is available here.
- The music, SFX and ambience are original and synthesized in code. They contain no samples, vocals or third-party melodies.
- The mix was checked with measurements (loudness, ducking depth, speech-band ratio, peaks), not by listening. A final listen on headphones and a phone speaker is recommended.
- The heavy pixel dithering makes the encode large (~90 MB at CRF 20). Platforms will re-encode on upload.
