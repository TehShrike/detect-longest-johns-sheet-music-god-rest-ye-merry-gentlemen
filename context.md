# Context: how this transcription workflow was built

Goal: turn the recording `God Rest ye Merry Gentlemen [IysS6qvk3tc].webm` (The Longest Johns, album
*Christmas At Sea*) into four-part sheet music on one score, by way of a **human-editable text
format** that can be corrected by hand and re-rendered. Eighth notes are the finest rhythm needed.

Current state (2026-12-19): the whole pipeline runs end to end. `score/god_rest_ye.ly` is an
automatically generated **draft**: bar lines, verse structure and most rhythms are solid; pitches need
correcting by ear (roughly half are right, the inner parts are the weakest). It has not been
hand-edited yet.

---

## The pipeline

```
webm --ffmpeg--> audio/song_mono.wav
     --Basic Pitch--> work/raw_post.npz (frame-level pitch salience), work/raw.mid, work/raw_notes.csv
taps --tap_beats.py--> work/beats_tapped.txt --align_beats.py--> work/beats.txt (beat map)
salience + beat map --transcribe.py--> work/voices.json (4 parts on an eighth-note grid)
voices.json + lyrics.txt --write_ly.py--> score/god_rest_ye.ly   <- THE EDITABLE INTERMEDIATE
.ly --LilyPond--> score/god_rest_ye.pdf + .midi
.midi + beat map --compare_audio.py--> score/compare.wav (score synthesized over the recording)
```

- `./render.sh [parts] [from] [to]`: the edit, render and listen loop (LilyPond, then compare.wav).
  `./render.sh 3` = Bass only against the recording; `./render.sh 1 40 60` = Lead, 0:40–1:00.
- `./pipeline.sh`: regenerates everything from the recording. `write_ly.py` **refuses to overwrite**
  `score/god_rest_ye.ly` unless given `--force`. Never use `--force` after hand edits have begun.

### Tools installed
- LilyPond 2.26 (`brew install lilypond`): engraving + MIDI.
- Python 3.11 venv in `.venv` (via `uv`): `basic-pitch` (Spotify, CoreML backend), `librosa`,
  `pretty_midi`, `music21`, `soundfile`, `matplotlib`.
  - Gotcha: `resampy` (a Basic Pitch dependency) imports `pkg_resources`, so it needs
    `setuptools<70` pinned in the venv.
- ffmpeg was already installed.

### Scripts (`scripts/`)
| Script | Role |
|---|---|
| `detect_notes.py` | Runs Basic Pitch (60–700 Hz, onset 0.5, frame 0.3, min note 80 ms). Saves the posteriorgrams (`note`, `onset`, `contour`; ~86 frames/s), which the transcriber uses instead of Basic Pitch's own note list. |
| `tap_beats.py` | Terminal tap tool: plays the song with `afplay`, records SPACE presses. Must run in its own terminal tab (raw keyboard input), not via `!` in Claude Code. |
| `align_beats.py` | Finds the global tap latency, smooths jitter, extrapolates missed beats, `--append` adds hand-placed beats. |
| `salience.py` | Shared helpers: slot grid from the beat map, per-slot salience (MIDI 36–76). |
| `transcribe.py` | Four-part beam-search Viterbi (details below). |
| `write_ly.py` | Writes the LilyPond file (layout details below). |
| `compare_audio.py` | Maps LilyPond MIDI back onto real time via the beat map, synthesizes, mixes with the original. |
| `overlay.py` | Diagnostic: draws the transcribed parts over the salience (`work/ov_*.png`). Unison parts overlap and hide each other in this plot. |
| `pianoroll.py`, `cqt_view.py`, `beatsync_view.py`, `slot_dump.py`, `summarize_notes.py`, `tuning_tempo.py`, `pan_analysis.py`, `find_verses.py` | Analysis tools used while working out the song's structure (see below). |

---

## What we learned about the recording

- **Group/voicing:** an all-male group, so the parts are TTBB, labelled Tenor 1 / Lead / Baritone /
  Bass. Close voicing in the low register is the hardest case for pitch detection: overtones overlap,
  and two singers on one pitch look like one note.
- **Stereo:** no clean per-singer panning (a broad, roughly central pan histogram, consistent with room
  sound), so stereo separation was not usable.
- **Tuning/key:** consistently about 17 cents flat of A440 across the song (no drift). The pitch
  classes D♯ F F♯ G♯ A♯ B C♯ (+ D natural as leading tone) mean **D♯/E♭ minor**. Written in **E♭ minor
  (6 flats)** to avoid double sharps (the leading tone is D♮; the final major chord has G♮).
- **Ending:** the final chord is **E♭ major** (a major chord ending a minor-key song), about
  111.15–115.0 s, after a held chord and a short breath (about 110.5–111.1 s).
- **Singing style:** heavy slides into notes and wide vibrato (visible as loops in the CQT
  spectrogram). This is the main source of wrong-neighbour-note errors.
- **Tempo:** librosa estimated ~112 BPM; the user's taps gave a very steady **109.5 taps/min**, slowing
  only in the last ~6 taps.
- **Meter (key finding):** in the verse 2 solo, the melody moves **two syllables per tap**. So a tap
  is a **half note**: the score is in **2/2**, one quarter note per syllable (like a hymnal), at
  half = 110. The eighth-note grid = **4 slots per tap**.
- **Structure:** sliding the verse-2 solo melody (as pitch classes) across the song located the
  verses. Each verse + chorus is **40 taps = 20 bars**. The pickup "God" of each verse is at tap
  **1.5, 41.5, 81.5, 121.5, 161.5** (there is no intro; the song opens on the pickup). Bars start on
  even taps. 100 bars + pickup in total.
  - Verse 2, lines 1–2 (taps 41.5–57.5) is a **Lead solo**; the others come back in on the pickup
    before bar 28.
  - The verses are only moderately similar to each other (salience correlation 0.2–0.45); choruses
    are more alike (0.5–0.67). So the arrangement changes per verse, and the score is written out
    in full rather than as one verse with five sets of lyrics.
  - Melody-in-Lead match (lines 1–2): v1 47%, v2 77%, v3 45%, v4 16%, v5 23%. In verses 4–5 the
    melody isn't found clearly in any single part.
- **Lyrics:** taken from the band's wiki and stored, syllabified, in `lyrics.txt`. The wiki line
  "Rejoicéd much in much in mind" was assumed to be a typo and entered as "Re-joic-èd much in mind".

## The beat map

- The user tapped quarter notes as they heard them (which turned out to be half notes in the score).
  They missed the first one or two taps and the final held chord/pause/last chord.
- `align_beats.py` found a **−160 ms** global offset (afplay start-up + reaction time). The offset
  curve had a second peak an eighth away (+115 ms); −160 was both stronger and the physically
  plausible one. A running linear fit (±4 beats) removed ~31 ms rms jitter, but raw taps are kept
  where the fit is off by >60 ms (the final slow-down). One beat was extrapolated before the first tap
  (0.062 s).
- Appended by hand: `109.60, 110.40, 111.15, 113.00, 114.85` (held chord, breath, final chord as a
  whole note starting on a downbeat at tap 200). The result is 202 beats = 804 eighth-note slots.

## The transcriber (`transcribe.py`)

- **Salience:** 0.5 × Basic Pitch `contour` (max over its 3 sub-bins per semitone) + 0.5 × `note`.
  It is averaged over each slot, skipping the first 30% (attack/slide), minus a floor of 0.1. Raw
  Basic Pitch notes were too fragmented to use directly. The floor subtraction mattered: without it,
  pitch-class (chroma) features were essentially uniform.
- **Search:** each slot's state is a 4-tuple (pitch or rest per part). Candidate pitches are the
  salience peaks of the slot and its neighbours, plus the top 3 in each part's range; parts can also
  simply hold their previous state. Beam width 800; vectorized numpy, ~30 s for the song (the first,
  unvectorized version took 5.5 min).
- **Costs:** reward for claimed salience above `claim`; ranges per part (hard and comfortable);
  leap costs; note changes cheap on quarter boundaries and expensive on off-beat eighths; key prior
  (out-of-key pitch classes cost extra, D♮ only lightly); the first eighth of each quarter is weighted
  0.6 (it often holds the slide into the note). Parts are kept in non-increasing pitch order (unisons
  allowed), so **parts are labelled by pitch**: crossings put notes in the wrong part.
- **Rests / unisons (user feedback):** the first versions produced many rests. The user pointed out
  that, apart from the verse 2 solo, those rests are really places where **two parts sing the same
  note**. Now `SOLOS = [(41.5, 57.5, {1})]` lists the only places where parts rest; everywhere else all
  four parts must sing, and doubling another part costs nothing extra (`dup=0`). About 13% of slots
  now contain a unison. If another part really rests somewhere, add it to `SOLOS`.
- **Repeated notes:** a held pitch is re-struck on a quarter boundary when Basic Pitch's onset map
  shows > 0.35 for that pitch.

## The LilyPond file (`write_ly.py` output)

- `\language "english"` (ef, bf, fs…), `\key ef \minor`, `\time 2/2`, `\tempo 2 = 110`,
  `\partial 4`.
- **Absolute pitches** (c = C3, c' = middle C, c, = C2), so editing one note never shifts the others.
  B naturals are spelled C♭ (in key).
- One variable per part (`tenorOne`, `lead`, `baritone`, `bass`), one bar per line, each ending
  with `% bar N  m:ss  (tap T)` to find it in the recording. A `% ---- Verse N ----` comment every 20
  bars, and a `sections` skip voice that prints the "Verse N" labels.
- Clean-up while writing: 1-slot isolated notes dropped; gaps of ≤3 slots filled by holding the
  previous note; notes split at bar lines with ties; fermata on the last note.
- Lyrics are only under the Lead (`\lyricsto "lead"`), one block per verse + chorus. Each block is
  padded with `_` skips to resync at the next verse when there are more notes than syllables, and
  warns in a comment when there are fewer.
- Layout: four staves in a ChoirStaff (tenors on treble-8 clef, the others on bass clef), MIDI
  instrument "choir aahs", `\RemoveEmptyStaves` (the resting staves vanish during the solo after
  the first system). Short names T1 / L / Bar / B.
- `compare_audio.py` starts notes 50 ms early, because measured playback sat ~70 ms behind the
  singers' consonants.

## Known problems in the draft

- Slides become wrong neighbour notes, especially in the verse 2 solo (e.g. "ye" bar 21 = A♮,
  should be B♭; "men" bar 22 = D♮, should be E♭).
- Pitch-order labelling: when singers cross, notes swap parts.
- Octave/harmonic confusion in the low register (an overtone of a low bass note can be read as a
  higher part's note). Tenor 1's long E♭4s in verse 1 may be a real held "Ooh" note or an overtone.
- Lyrics drift wherever the Lead line has the wrong number of notes; verses 4–5 are least reliable.
- The breath before the final chord is not notated.

## Open questions for the user
1. Which parts sing words and which sing "Ooh", and where? Then lyrics/"Ooh" go under the right staves.
2. Four staves, or two hymnal-style staves (T1+Lead on one, Bari+Bass on the other)?
3. Is the six-flat spelling (E♭ minor) OK, or six sharps (D♯ minor)?

## Ideas not yet tried
- Decide each quarter note's pitch from its settled second half only (a quarter-note grid, with
  eighths only where evidence is strong), to cut slide errors further.
- Use the verse-to-verse repetition (especially the choruses) as a prior where a verse is unclear.
- Suppress overtones explicitly (penalize a pitch exactly an octave or twelfth above a strong lower pitch).
- If detection is the bottleneck: Melodyne (polyphonic, with a correction GUI, paid), or research
  models trained on vocal quartets (Cuesta et al., multi-F0 estimation + voice assignment for SATB).
- Ruled out: stereo separation (no clean panning); Demucs-style separation (doesn't split
  individual voices); speech-to-text for lyrics (the lyrics are known, and it can't attribute words
  to parts).

## Environment notes
- A local hook rejects `cd` into the current working directory; run commands from the project root
  without `cd`, or `cd` into a subfolder inside a subshell.
- `work/` holds intermediate data and diagnostic PNGs; `audio/` the extracted WAVs. Both can be
  regenerated with `./pipeline.sh` (Basic Pitch is skipped if `work/raw_post.npz` exists).
