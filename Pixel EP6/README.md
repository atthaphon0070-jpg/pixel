# Pixel EP6 — Can Tiny Swimmers Survive Your Stomach?

BioPixel 2.0 · Comedy Adventure Science · 9:16 · 1080×1920 · 30 fps · 58.0 s · H.264 + AAC

## Deliverables (`Final/`)
| File | Description |
|---|---|
| `Pixel_EP06_Can_Tiny_Swimmers_Survive_Your_Stomach.mp4` | Final video with burned-in English subtitles |
| `Pixel_EP06_Can_Tiny_Swimmers_Survive_Your_Stomach_CLEAN_no_subtitles.mp4` | Clean version (branding + science labels, no subtitles) |
| `Pixel_EP06_Cover.png` | Cover image, 1080×1920 |
| `../Subtitles/Pixel_EP06_English.srt` | English SRT |

Other exports: `Audio_Mix/` (master WAV + separate narration / music / SFX / ambience stems),
`Swimmer_Characters/` (reusable lead-character sprites + JSON definitions),
`Facial_Expressions/` (expression sheets for each lead), `Animation/` (editable production source).

## Narration (originals preserved unmodified in `Assets/Narration_Original/`)
| File | Length | Placed at | Transcript |
|---|---|---|---|
| VOICE 01 | 6.43 s | 0.15 s | Uh-oh, these tiny swimmers just took a very wrong turn, and their adventure is only beginning. |
| VOICE 02 | 6.77 s | 6.95 s | Some get caught between the teeth, while others become trapped in sticky saliva. Not exactly a great start. |
| VOICE 03 | 5.72 s | 14.10 s | One big swallow, and the tongue sends them sliding toward the throat. Hold on, little guys! |
| VOICE 04 | 5.88 s | 20.25 s | Muscle contractions push them through the esophagus, straight toward their next destination: the stomach. |
| VOICE 05 | 6.84 s | 27.55 s | But this is no swimming pool. Powerful stomach acid and digestive enzymes begin damaging their cellular structures. |
| VOICE 06 | 6.19 s | 36.00 s | Their movement stops, and their cellular components are gradually broken down. This journey ends here. |
| VOICE 07 | 7.16 s | 45.40 s | The digestive system has one job here: breaking things down. Definitely the wrong destination for these little swimmers. |

Total narration 45.0 s. It fits in 58 s without changes to the audio: no time-stretching, re-voicing or trimming.

## Timeline
| Time | Scene |
|---|---|
| 0.0–5.0 | **The wrong entrance.** Already moving inside the mouth. C bonks a tooth and spins, B panics, A turns back, then a crash zoom onto C stuck in a saliva pocket |
| 5.0–13.9 | **The sticky trap.** Macro view (MAGNIFIED VIEW): C is held by an elastic strand. A whip pan shows two swimmers wedged between teeth, then C is released like a slingshot. Line-up reaction shot |
| 13.9–15.8 | **The big swallow.** Low-angle ride across the huge tongue toward the throat |
| 15.8–17.9 | **Swallowing pathway.** Cutaway view: tongue pushes back, soft palate rises, epiglottis closes the airway, bolus enters the esophagus |
| 17.9–22.9 | **Esophagus roller coaster.** First-person ride with camera roll, contraction rings and the PERISTALSIS label |
| 22.9–24.9 | **Peristalsis cutaway.** A muscle contraction wave pushes the bolus down |
| 24.9–27.3 | **Lower esophageal sphincter.** It opens, followed by a single soft amber burst into the stomach |
| 27.3–35.8 | **Welcome to the stomach.** Huge reveal of folds and gastric fluid. A floats like it's a pool day, then acid sparks and enzyme particles arrive |
| 35.8–45.0 | **The wrong environment.** Cell-scale view (TIME COMPRESSED): tail movement slows, expressions turn tired then peaceful, and the cells gently break up into pixel particles |
| 45.0–54.6 | **Scientific reveal.** Extreme pull-back to the DIGESTIVE SYSTEM cutaway: mouth, throat, esophagus, stomach and an animated pathway |
| 54.6–58.0 | **Loop return.** Fast zoom back into the mouth that matches the camera, cast positions and music phase of frame 0 |

## How it was made
- The look is fully procedural: Python/NumPy, rendered at 360×640 pixel-art resolution with material colour ramps and ordered dithering, then upscaled 3× with nearest neighbour. Shading uses height fields and signed distance fields, so the organs are smooth and organic rather than built from blocks.
- The three leads share one procedural rig (head, midpiece, flagellum; eyes, brows, lids and mouth) with per-character traits:
  - A (Confident): determined brows
  - B (Nervous): large eyes, sweat drop
  - C (Clumsy): asymmetric eyes, dizzy spins
- The music is an original chiptune written for this episode at about 124 BPM. Thirty bars fit the 58 s loop exactly, and the tail wraps around so the loop is seamless. All SFX and ambience are synthesised; no samples or copyrighted material are used.
- Mix:
  - Music sits about 15 dB under the narration during speech: −9 dB of ducking with a 30 ms attack and 350 ms release.
  - The music also has a presence dip around 2.8 kHz.
  - Master: −14.2 LUFS integrated, true peak −1.9 dBTP (measured on the final MP4).
- Rebuild everything with `Animation/build_all.sh`.

## Notes
- Science honesty: the eyes, personalities and comedy are fictional storytelling devices, not real cell behaviour. Breakdown is shown time-compressed. The digestive tract leads only through the gut and does not connect to the reproductive organs.
- Subtitles were transcribed from the original audio with an offline Whisper model. Cue timing comes from the measured pauses in the speech.
