# BioPixel Original Movie — EP.01 "The Journey of Life"
*BioPixel by Boxer. A fictional adventure inspired by human biology.*

## Deliverables

| Item | Path |
|---|---|
| **Final movie, high quality** (native 1920×1080, 30 fps, H.264 + AAC 48 kHz, premium subtitles burned in) | `Final/BioPixel_Movie_EP01_The_Journey_of_Life_HQ.mp4` (~6 Mb/s, ~465 MB; delivered directly, not stored in git) |
| Clean version, high quality (no burned subtitles) | `Final/BioPixel_Movie_EP01_The_Journey_of_Life_CLEAN_no_subtitles_HQ.mp4` (delivered directly, not stored in git) |
| Compact copy in the repository (same picture, ~1.1 Mb/s so it fits GitHub's 100 MB file limit) | `Final/BioPixel_Movie_EP01_The_Journey_of_Life.mp4` |
| English subtitles: animated, styled (ASS) and plain (SRT); one line at a time | `Subtitles/BioPixel_Movie_EP01_The_Journey_of_Life.en.ass`, `.en.srt` |
| Thumbnail | `Final/BioPixel_Movie_EP01_thumbnail.png` |
| Chapter renders (10) | `Chapter_01/` … `Chapter_10/` |
| Master timeline (sentence level, word alignment, shot list) | `Master_Timeline/` |
| Original narration (byte-identical copies of the source files) | `Audio_Original/` |
| Narration master / final mix (FLAC) | `Audio_Mix/` |
| Music stem, music stem after ducking | `Music/` |
| Sound effects + ambience stem | `Sound_Effects/` |
| Character sheets | `White_Hero/`, `Supporting_Swimmers/`, `Human_Characters/` |
| Route maps | `Male_Anatomy/route_map_male.png`, `Female_Anatomy/route_map_female.png` |
| Project (complete source: engine, chapters, audio, assembly) | `Project/` |

### Rebuild from source
```
cd "BioPixel Movie EP01/Project"
python3 timeline.py          # narration master + timeline
python3 subtitles.py         # single-line premium subtitles (.ass + .srt)
python3 render.py --all -j 4 # frames -> Render/chapter_XX.mkv (native 1920x1080; BP_SCALE=1 gives the old 640x360)
python3 audio.py             # music + SFX stems, ducked premix
python3 assemble.py concat audio send final chapters thumb
```

## Chapters
| # | Title | Starts |
|---|---|---|
| 1 | When Two Worlds Meet | 0:00 |
| 2 | The Little Hero Is Born | 0:21.6 |
| 3 | The Great Departure | 1:19.5 |
| 4 | The Acid Desert | 2:06.6 |
| 5 | The Mucus Maze | 3:08.2 |
| 6 | The Last Survivors | 3:55.3 |
| 7 | The Golden Egg | 4:57.5 |
| 8 | A New Beginning | 6:46.9 |
| 9 | Nine Months of Love | 7:31.3 |
| 10 | Hello, World! | 8:50.0 |

## Version 2 upgrades
* **Resolution:** the pixel engine now draws natively at 1920×1080. Earlier it drew at 640×360 and
  scaled each pixel up 3×. The art, layout and animation are unchanged, but outlines, faces, curves,
  shading and the ordered-dither texture are now three times finer. The dither cell is 2 px, so
  surfaces keep a light hand-made pixel texture.
* **Subtitles:** each sentence appears on one line. Long sentences continue on a new single line,
  timed to the spoken words, and only one line is on screen at a time. Each line pops in (fade, a
  small scale overshoot and a slight rise) on a soft rounded dark pill, then fades out. Character
  dialogue is tinted warm gold to set it apart from the narrator.
* **Quality:** the HQ versions use about 6 Mb/s (two-pass) and are delivered directly, not stored
  in git, because files in the repository are capped at 100 MB. A CRF 16 archive encode (about
  870 MB) can be rebuilt with `assemble.py hq`. GitHub releases could not be created from this
  session.

## Runtime conflict and how it was resolved
The three narration files add up to **600.607 s**, which is over the 10:00 limit before any
lead-in, chapter breathing room or end title. No sentence was removed, rewritten or regenerated,
and no audio was time-stretched. The fix:
* Only the **silent pauses between sentences** were shortened, each by at most 0.14 s and never
  below 0.28 s. Each cut is in silence and has a 15 ms fade.
* Added a 0.8 s lead-in, gaps of 1.1 s and 1.3 s between parts, a dramatic pause before
  "Then suddenly, a cry filled the room.", and a 7 s tail for the end title.

**Final runtime: 596.16 s (9:56).** Every narrated word is in the movie, in its original order and
at its original pitch and speed.

## Audio
* Narration: the supplied MP3s, decoded and resampled to 48 kHz. The source files in
  `Audio_Original/` are untouched (MD5 verified).
* Music: an original chiptune-orchestral score, synthesized in code (`Project/audio.py`): pulse and
  triangle lead, string pad, bells, music box and light drums. A recurring **hero motif**
  (rising "question" phrase) returns in every chapter. It plays in minor for the acid desert,
  the maze and the last survivors, and in full on strings and bells for the finale. The music
  drops out before the newborn's cry.
* Ducking: music sits 16 dB under the narration (attack 80 ms, release 400 ms); sound effects
  are ducked 6 dB.
* Master: **−14.0 LUFS integrated, −1.5 dBTP true peak** (two-pass loudnorm), AAC 192 kb/s, 48 kHz (measured on the final MP4: −14.1 LUFS, −1.0 dBTP).

## Science notes in the film (simplified, on-screen)
Sperm development takes about two months; maturation in the epididymis; 23 + 23 = 46 chromosomes;
vaginal acidity, partly buffered by seminal fluid; cervical mucus changes around ovulation;
capacitation; fertilization in the fallopian tube (ampulla); enzymes from the acrosome; the egg
blocks additional sperm after fusion; the zygote (not the sperm) develops; cleavage, then a
blastocyst around day 5; implantation in the endometrium; embryo becomes a fetus (week 10 to 12);
the placenta and cord exchange oxygen, nutrients and waste **without the bloodstreams directly
mixing**; about 40 weeks of pregnancy. WEEK markers show **gestational age**, counted from the
last menstrual period (about two weeks more than the time since fertilization). This is stated on
screen at the first marker and at week 40. The birth is shown respectfully: a corridor, a door and
light, then the family.

## Limitations and notes (honest list)
1. **Transcription was done offline** with an open-source recognizer, because the
   higher-quality speech models could not be downloaded in this environment. Sentences were
   force-aligned and checked with constrained grammars. A few words are uncertain, so please
   check these subtitle lines:
   * B05 "**In the darkness**, it looked like an enormous, unfamiliar desert." (the alternative
     heard was "In his imagination").
   * B11 "a strange **green** bacterium" (the recognizer leaned toward "clean"; "green" was
     kept because it matches the character design).
   The narration audio itself is unaffected; only the subtitle text depends on this.
2. **Earlier BioPixel episodes (EP14/EP15) were not available** in the workspace. The white
   hero was designed from the written brief (pearl-white oval head, big expressive eyes,
   flexible tail), so check it against the established series design.
3. Music and sound effects are **procedurally synthesized**. They are original and consistent,
   but simpler than a hand-composed or recorded score. The stems are delivered separately so
   they can be replaced.
4. Characters use simple **amplitude-driven** lip-sync (mouth opens with the narration
   envelope during that character's lines). There are no phoneme visemes.
5. The **compact copy in the repository** uses about 1.1 Mb/s video so it stays under GitHub's
   100 MB file limit, so fine texture softens in fast, busy scenes. Watch the **HQ file**
   for the full picture quality.
6. Lossless intermediates and WAV files are not committed (they are too large). Every stem is
   delivered as FLAC.
