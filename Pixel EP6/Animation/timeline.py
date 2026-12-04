"""Narration placement + subtitle generation (from measured speech timing of the 7 original files)."""
NARR = [  # file, start time in video (s), [(speech_start, speech_end, text), ...] relative to file
 ("VOICE 01.mp3", 0.15, [(0.06, 3.85, "Uh-oh, these tiny swimmers just took a very wrong turn,"), (4.23, 6.25, "and their adventure is only beginning.")]),
 ("VOICE 02.mp3", 6.95, [(0.07, 4.59, "Some get caught between the teeth, | while others become trapped in sticky saliva."), (5.01, 6.58, "Not exactly a great start.")]),
 ("VOICE 03.mp3", 14.10, [(0.05, 1.41, "One big swallow,"), (1.59, 4.00, "and the tongue sends them sliding toward the throat."), (4.48, 5.54, "Hold on, little guys!")]),
 ("VOICE 04.mp3", 20.25, [(0.08, 4.66, "Muscle contractions push them through the esophagus, | straight toward their next destination:"), (5.07, 5.70, "the stomach.")]),
 ("VOICE 05.mp3", 27.55, [(0.08, 1.57, "But this is no swimming pool."), (1.96, 6.72, "Powerful stomach acid and digestive enzymes | begin damaging their cellular structures.")]),
 ("VOICE 06.mp3", 36.00, [(0.06, 1.21, "Their movement stops,"), (1.40, 4.13, "and their cellular components are gradually broken down."), (4.67, 6.04, "This journey ends here.")]),
 ("VOICE 07.mp3", 45.40, [(0.11, 2.25, "The digestive system has one job here:"), (2.61, 3.74, "breaking things down."), (4.13, 6.99, "Definitely the wrong destination for these little swimmers.")]),
]

def wrap(text, maxc=30):
    w = text.split()
    if len(text) <= maxc:
        return [text]
    best = None
    for i in range(1, len(w)):
        a, b = " ".join(w[:i]), " ".join(w[i:])
        s = max(len(a), len(b))
        if best is None or s < best[0]:
            best = (s, [a, b])
    return best[1]

def cues():
    out = []
    for f, off, chunks in NARR:
        for s, e, txt in chunks:
            parts = [p.strip() for p in txt.split("|")]
            tot = sum(len(p) for p in parts)
            t = s
            for p in parts:
                d = (e - s) * len(p) / tot
                out.append([off + t, off + t + d, wrap(p)])
                t += d
    # extend each cue slightly for readability, never overlapping the next
    for i, c in enumerate(out):
        nxt = out[i + 1][0] if i + 1 < len(out) else 99
        c[1] = min(c[1] + 0.25, nxt - 0.02)
    return out

def fmt(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

if __name__ == "__main__":
    import sys
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        for i, (a, b, lines) in enumerate(cues(), 1):
            fh.write(f"{i}\n{fmt(a)} --> {fmt(b)}\n" + "\n".join(lines) + "\n\n")
