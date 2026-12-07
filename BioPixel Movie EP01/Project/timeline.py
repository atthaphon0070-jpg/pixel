"""Master timeline builder for BioPixel Movie EP01 - The Journey of Life.

The original narration is the master clock.  This script:
  * loads the forced-alignment of the three original narration parts,
  * joins them into one continuous timeline,
  * tightens ONLY the silent pauses between sentences (spoken words are never
    cut, stretched or re-timed) so the film fits the 10:00 maximum,
  * inserts a few deliberate emotional pauses,
  * writes the assembled narration track (48 kHz) and the master timeline JSON,
  * writes the English SRT subtitle file.
"""
import json, os, re, subprocess
import numpy as np
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 48000
LEAD_IN = 0.80          # seconds of picture before the first word
PART_GAP = {"B": 1.10, "C": 1.30}   # silence before parts B and C
TAIL = 7.00             # ending: family hold + title + credit + fade
MIN_GAP = 0.28          # never tighten a pause below this
TRIM = 0.14             # remove at most this much silence from each pause

# Extra breathing room (seconds) inserted BEFORE the sentence starting with key.
EXTRA_BEFORE = {
    "A": {"Deep inside the man's body": 0.4, "Then one evening": 0.25},
    "B": {"And then he saw it": 0.6},
    "C": {"And there it was": 0.5, "Then suddenly, a cry": 0.9, "The baby had arrived": 1.3},
}

SPEAKERS = {
    "Whoa! How do you control": "hero", "Yep. Completely": "hero", "Is this seriously": "hero",
    "Wait! Nobody told": "hero", "Does anybody have a map": "hero", "Okay... definitely not home": "hero",
    "You're not from around here": "bacterium", "Honestly, I don't": "hero", "Ha! Good luck": "bacterium",
    "Worst vacation": "hero", "Follow me.": "hero", "We've passed this spot": "companion",
    "Exactly. I'm checking": "hero", "Wow... this place": "hero", "Please tell me": "hero",
    "Okay. Definitely not friendly": "hero", "Great. Another decision": "hero",
    "Wait... that's what": "hero", "So... I came all": "hero", "What took you so long": "egg",
    "You wouldn't believe the traffic": "hero", "Did you feel that": "father",
}


def load_audio(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ar", str(SR), "-ac", "1",
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def build():
    parts = {}
    for p in "ABC":
        parts[p] = {
            "audio": load_audio(os.path.join(ROOT, "Audio_Original", f"Movie_EP01_Part_{p}.mp3")),
            "sents": json.load(open(os.path.join(ROOT, "Master_Timeline", f"align_{p}.json"))),
        }
    out = [np.zeros(int(LEAD_IN * SR), np.float32)]
    t = LEAD_IN
    sentences = []
    fade = int(0.015 * SR)
    for p in "ABC":
        a = parts[p]["audio"]
        ss = parts[p]["sents"]
        if p in PART_GAP:
            out.append(np.zeros(int(PART_GAP[p] * SR), np.float32)); t += PART_GAP[p]
        n = len(ss)
        # cut points in original time: block i spans [lo_i, hi_i]
        for i, s in enumerate(ss):
            if i == 0:
                lo = 0.0
            else:
                g = s["start"] - ss[i - 1]["end"]
                g2 = max(MIN_GAP, g - TRIM) if g > MIN_GAP else g
                lo = s["start"] - g2 / 2 if g > MIN_GAP else (ss[i - 1]["end"] + s["start"]) / 2
            if i == n - 1:
                hi = len(a) / SR
            else:
                g = ss[i + 1]["start"] - s["end"]
                g2 = max(MIN_GAP, g - TRIM) if g > MIN_GAP else g
                hi = s["end"] + g2 / 2 if g > MIN_GAP else (s["end"] + ss[i + 1]["start"]) / 2
            extra = 0.0
            for k, v in EXTRA_BEFORE.get(p, {}).items():
                if s["text"].startswith(k):
                    extra = v
            if extra:
                out.append(np.zeros(int(extra * SR), np.float32)); t += extra
            seg = a[int(lo * SR):int(hi * SR)].copy()
            if len(seg) > 2 * fade:
                seg[:fade] *= np.linspace(0, 1, fade)
                seg[-fade:] *= np.linspace(1, 0, fade)
            off = t - lo
            speaker = "narrator"
            for k, v in SPEAKERS.items():
                if s["text"].startswith(k):
                    speaker = v
            sentences.append({
                "id": f"{p}{i:02d}", "part": p, "text": s["text"], "speaker": speaker,
                "orig_start": s["start"], "orig_end": s["end"],
                "start": round(s["start"] + off, 3), "end": round(s["end"] + off, 3),
                "words": [[w, round(x + off, 3), round(y + off, 3)] for w, x, y in s["words"]],
            })
            out.append(seg); t += len(seg) / SR
    out.append(np.zeros(int(TAIL * SR), np.float32)); t += TAIL
    narr = np.concatenate(out)
    total = len(narr) / SR
    return narr, sentences, total


def split_cue(s, maxc=84):
    """Split long sentences into subtitle cues at word boundaries using word timings."""
    words = s["text"].split()
    if len(s["text"]) <= maxc:
        return [(s["start"], s["end"], s["text"])]
    # map display words to aligned words (same count after normalisation)
    norm = [re.findall(r"[a-z']+", w.lower()) for w in words]
    timing = s["words"]; k = 0; times = []
    for nw in norm:
        if nw:
            times.append((timing[k][1], timing[k + len(nw) - 1][2])); k += len(nw)
        else:
            times.append(times[-1] if times else (s["start"], s["start"]))
    nparts = int(np.ceil(len(s["text"]) / maxc))
    target = len(s["text"]) / nparts
    cues = []; cur = []; cs = None
    for w, tm in zip(words, times):
        if cs is None:
            cs = tm[0]
        cur.append(w)
        txt = " ".join(cur)
        if len(txt) >= target and (w.endswith(",") or len(txt) >= target + 12) and len(cues) < nparts - 1:
            cues.append((cs, tm[1], txt)); cur = []; cs = None
    if cur:
        cues.append((cs, s["end"], " ".join(cur)))
    return cues


def wrap2(txt, width=44):
    if len(txt) <= width:
        return txt
    words = txt.split(); best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        sc = max(len(a), len(b))
        if best is None or sc < best[0]:
            best = (sc, a + "\n" + b)
    return best[1]


def srt_time(x):
    ms = int(round(x * 1000)); h = ms // 3600000; m = ms // 60000 % 60; s = ms // 1000 % 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms % 1000:03d}"


def write_srt(sentences, path):
    cues = []
    for s in sentences:
        cues += split_cue(s)
    # comfortable reading: extend each cue up to 0.6 s but never into the next one
    lines = []
    for i, (a, b, txt) in enumerate(cues):
        nxt = cues[i + 1][0] if i + 1 < len(cues) else b + 2
        b2 = min(max(b + 0.35, a + 1.0), nxt - 0.05)
        lines.append(f"{i + 1}\n{srt_time(a - 0.05)} --> {srt_time(b2)}\n{wrap2(txt)}\n")
    open(path, "w").write("\n".join(lines))
    return len(cues)


if __name__ == "__main__":
    narr, sentences, total = build()
    mt = os.path.join(ROOT, "Master_Timeline")
    wavfile.write(os.path.join(ROOT, "Audio_Mix", "narration_master.wav"), SR, narr.astype(np.float32))
    durs = {p: round(len(load_audio(os.path.join(ROOT, "Audio_Original", f"Movie_EP01_Part_{p}.mp3"))) / SR, 3) for p in "ABC"}
    json.dump({"fps": 30, "duration": round(total, 3), "source_durations": durs,
               "source_total": round(sum(durs.values()), 3), "sentences": sentences},
              open(os.path.join(mt, "master_timeline.json"), "w"), indent=1)
    n = write_srt(sentences, os.path.join(ROOT, "Subtitles", "BioPixel_Movie_EP01_The_Journey_of_Life.en.srt"))
    print("sources", durs, "sum", sum(durs.values()))
    print("movie duration", round(total, 3), "sentences", len(sentences), "cues", n)
    for s in sentences:
        if s["speaker"] != "narrator":
            print(s["id"], s["speaker"], s["start"], s["text"])
