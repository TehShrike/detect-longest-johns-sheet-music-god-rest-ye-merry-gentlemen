"""Write the four transcribed voices (work/voices.json) + lyrics.txt as an editable LilyPond file.

usage: write_ly.py OUT.ly [--force]

Layout of the generated file:
  * one variable per voice (tenorOne, lead, baritone, bass), one bar per line,
    each line ending with a comment:  % bar N  m:ss  (tap T)  so you can find it in the recording
  * pitches are absolute (c = C3, c' = middle C) so editing one note never shifts the others
  * key of E-flat minor, 2/2 time, quarter note = one syllable of the melody
  * lyrics per verse under the Lead, as \\lyricsto blocks
"""
import sys, os, json, re

OUT = sys.argv[1]
if os.path.exists(OUT) and "--force" not in sys.argv:
    sys.exit(f"{OUT} exists; refusing to overwrite your edits (pass --force to regenerate)")

J = json.load(open("work/voices.json"))
PER_TAP = J["per_tap"]                 # 4 slots per tap; a tap is a half note, so a slot is an eighth
EDGES = J["edges"]
N = len(J["voices"][0])
START = 2                              # slot of the pickup ("God" = tap 1.5)
BAR = 8                                # slots per 2/2 bar
VERSE = 160                            # slots per verse + chorus (40 taps)
VARS = ["tenorOne", "lead", "baritone", "bass"]
NAMES = ["Tenor 1", "Lead", "Baritone", "Bass"]
SHORT = ["T1", "L", "Bar", "B"]
CLEFS = ['"treble_8"', '"treble_8"', "bass", "bass"]

PC = {0: "c", 1: "df", 2: "d", 3: "ef", 4: "e", 5: "f", 6: "gf", 7: "g", 8: "af", 9: "a", 10: "bf", 11: "cf"}
DUR = {8: "1", 6: "2.", 4: "2", 3: "4.", 2: "4", 1: "8"}


def pitch(m):
    pc = m % 12
    octave = m // 12 if pc == 11 else m // 12 - 1      # C-flat belongs to the octave above B
    d = octave - 3
    return PC[pc] + ("'" * d if d > 0 else "," * -d)


def clean(seq):
    """seq: list of [midi|None, attack]. Drop 1-slot blips, then sustain notes through short gaps."""
    seq = [list(x) for x in seq]
    n = len(seq)
    for t in range(n):
        if seq[t][0] is not None and seq[t][1]:
            end = t + 1
            while end < n and seq[end][0] == seq[t][0] and not seq[end][1]:
                end += 1
            before = t == 0 or seq[t - 1][0] is None
            after = end >= n or seq[end][0] is None
            if end - t == 1 and before and after:
                seq[t] = [None, False]
    t = 0
    while t < n:
        if seq[t][0] is None and t > 0 and seq[t - 1][0] is not None:
            end = t
            while end < n and seq[end][0] is None:
                end += 1
            if end < n and end - t <= 3:
                for k in range(t, end):
                    seq[k] = [seq[t - 1][0], False]
            t = end
        else:
            t += 1
    if seq[0][0] is not None:
        seq[0][1] = True
    return seq


def events(seq, lo, hi):
    """Group slots lo..hi-1 into (midi|None, start, length) events; a new event on pitch change or attack."""
    ev = []
    for t in range(lo, hi):
        m, att = seq[t]
        if ev and ev[-1][0] == m and not (m is not None and att):
            ev[-1][2] += 1
        else:
            ev.append([m, t, 1])
    return ev


def split_lengths(pos, length):
    """Break a note at bar position pos (0-7, in eighths) of `length` slots into notatable values."""
    allowed = {8: (0,), 6: (0, 2), 4: (0, 2, 4), 3: (0, 2, 4), 2: (0, 2, 4, 6), 1: tuple(range(8))}
    out = []
    while length > 0:
        v = max(k for k in DUR if k <= length and pos in allowed[k] and pos + k <= 8)
        out.append(v)
        pos += v
        length -= v
    return out


def stamp(slot):
    t = EDGES[min(slot, len(EDGES) - 1)]
    return f"{int(t // 60)}:{t % 60:04.1f}"


def voice_music(v, seq, verse_marks):
    lines = []
    bars = [(START, START + 2, 0)]                       # pickup bar
    b = 1
    s = START + 2
    while s < N:
        bars.append((s, min(s + BAR, N), b))
        s += BAR
        b += 1
    ev = events(seq, START, N)
    last_note = max(i for i, e in enumerate(ev) if e[0] is not None)
    for lo, hi, bar_no in bars:
        toks = []
        for i, (m, st, ln) in enumerate(ev):
            a, z = max(st, lo), min(st + ln, hi)
            if a >= z:
                continue
            pos = (a - START - 2) % BAR if bar_no else 6 + (a - START)
            parts = split_lengths(pos, z - a)
            for j, part in enumerate(parts):
                tok = ("r" if m is None else pitch(m)) + DUR[part]
                if m is not None and (j < len(parts) - 1 or z < st + ln):
                    tok += "~"
                if i == last_note and z == st + ln and j == len(parts) - 1:
                    tok += "\\fermata"
                toks.append(tok)
        tap = 1 + lo / PER_TAP
        lines.append(f"  {' '.join(toks):<46} |  % bar {bar_no:<3} {stamp(lo)}  (tap {tap:g})")
    return lines


def read_lyrics(path="lyrics.txt"):
    blocks, cur = {}, None
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"\[(.+)\]", line)
        if m:
            cur = m.group(1)
            blocks[cur] = []
        else:
            blocks[cur].append(line)
    return blocks


def syllables(lines):
    return [w for w in " ".join(lines).split() if w not in ("--", "__")]


def main():
    seqs = [clean(s) for s in J["voices"]]
    n_verses = 5
    verse_marks = {START + VERSE * k: f"Verse {k + 1}" for k in range(n_verses)}
    # snap marks to the first event at or after the verse start in Tenor 1
    lyr = read_lyrics()
    chorus = lyr["chorus"]

    out = []
    out.append('\\version "2.24.0"')
    out.append('\\language "english"')
    out.append("")
    out.append("% Draft transcription generated by scripts/write_ly.py from the recording.")
    out.append("% Pitches are ABSOLUTE: c = C3, c' = middle C, c, = C2.  Editing one note never moves the others.")
    out.append("% Durations: 1 whole, 2 half, 4 quarter, 8 eighth, add . for dotted, ~ ties to the next note.")
    out.append("% One bar per line; the comment gives the bar number, the time in the recording and the tap number.")
    if J.get("method") == "singers":
        out.append("% Each part is one SINGER, told apart by his position in the stereo mix (scripts/stems.py), so a line")
        out.append("% stays in its staff when parts cross. To hear one singer on his own: audio/stem_<n>_<part>.wav.")
    else:
        out.append("% Voices are labelled by pitch (highest = Tenor 1); where singers cross, notes may be in the wrong part.")
    out.append("")
    out.append("\\header {")
    out.append('  title = "God Rest Ye Merry Gentlemen"')
    out.append('  subtitle = "as sung by The Longest Johns on Christmas at Sea"')
    out.append('  subsubtitle = "transcription draft"')
    out.append("  tagline = ##f")
    out.append("}")
    out.append("")
    out.append("global = {")
    out.append("  \\key ef \\minor")
    out.append("  \\time 2/2")
    out.append("  \\tempo 2 = 110")
    out.append("  \\partial 4")
    out.append("}")
    out.append("")
    out.append("% Section labels (printed above the top staff)")
    marks = '  \\partial 4 \\mark \\markup \\bold "Verse 1" s4 |'
    for k in range(1, n_verses):
        marks += f' s1*19 s2. \\mark \\markup \\bold "Verse {k + 1}" s4 |'
    marks += f" s1*{(N - START - 2) // BAR - 20 * (n_verses - 1)}"
    out.append("sections = {")
    out.append(marks)
    out.append("}")
    for v, var in enumerate(VARS):
        out.append("")
        out.append(f"{var} = {{")
        out.append("  \\global")
        music = voice_music(v, seqs[v], verse_marks)
        for i, line in enumerate(music):
            bar_no = i  # music[0] is the pickup
            if bar_no % 20 == 0 and bar_no // 20 < n_verses:
                out.append(f"  % ---------------- Verse {bar_no // 20 + 1} ----------------")
            out.append(line)
        out.append('  \\bar "|."')
        out.append("}")

    # lyrics for the Lead, verse by verse, resynchronised at every verse
    out.append("")
    out.append("% Words under the Lead. Each verse block must have one syllable per note (tied notes count once).")
    out.append("% Use _ to skip a note (melisma) and __ after a syllable for a held-word line.")
    out.append("leadWords = \\lyricmode {")
    ev_all = events(seqs[1], START, N)
    for k in range(n_verses):
        lo, hi = START + VERSE * k, START + VERSE * (k + 1)
        n_notes = sum(1 for m, st, ln in ev_all if m is not None and lo <= st < hi)
        text = lyr[f"verse {k + 1}"] + chorus
        n_syl = len(syllables(text))
        out.append(f"  % Verse {k + 1}: {n_syl} syllables, {n_notes} detected Lead notes")
        for line in text:
            out.append(f"  {line}")
        if n_notes > n_syl:
            out.append(f"  {' '.join(['_'] * (n_notes - n_syl))}  % unused notes (resync for next verse)")
        elif n_notes < n_syl:
            out.append(f"  % WARNING: {n_syl - n_notes} more syllables than notes - the next verse will start early")
    out.append("}")

    out.append("")
    out.append("\\score {")
    out.append("  \\new ChoirStaff <<")
    for v, var in enumerate(VARS):
        out.append(f'    \\new Staff \\with {{ instrumentName = "{NAMES[v]}" shortInstrumentName = "{SHORT[v]}" midiInstrument = "acoustic grand" }}')
        extra = "\\sections " if v == 0 else ""
        out.append(f'      {{ \\clef {CLEFS[v]} << {extra}\\new Voice = "{var}" \\{var} >> }}')
        if var == "lead":
            out.append('    \\new Lyrics \\lyricsto "lead" \\leadWords')
    out.append("  >>")
    out.append("  \\layout { \\context { \\Staff \\RemoveEmptyStaves } }")
    out.append("  \\midi { }")
    out.append("}")
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    open(OUT, "w").write("\n".join(out) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
