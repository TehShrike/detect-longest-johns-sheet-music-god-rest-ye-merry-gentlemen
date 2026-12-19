# Context: how this transcription workflow was built

Goal: turn the recording `God Rest ye Merry Gentlemen [IysS6qvk3tc].webm` (The Longest Johns, album
*Christmas At Sea*) into four-part sheet music on one score, by way of a **human-editable text
format** that can be corrected by hand and re-rendered. Eighth notes are the finest rhythm needed.

Current state (2026-12-19, second pass): the whole pipeline runs end to end, and the parts are now
**singers**, told apart by their position in the stereo mix, instead of "1st to 4th highest note".
- `score/god_rest_ye.ly` is the **second-pass draft**, regenerated with the new method. It has not
  been hand-edited yet. The first-pass draft (pitch-order parts, with the timing bug described below)
  is in git, commit `0272afa`.
- Measured against the known tune (`scripts/tune_match.py`), the Lead part has the right pitch on
  44% of the tune's quarter notes in the first draft (64/78/46/18/16% for verses 1–5) and on 86% in
  the second (88/84/93/78/86%). The other three parts have no such ruler; check them by ear against
  their stems.

---

## The pipeline

```
webm --ffmpeg--> audio/song_mono.wav, audio/song_stereo.wav
song_mono   --Basic Pitch--> work/raw_post.npz (frame-level pitch salience), work/raw.mid, work/raw_notes.csv
song_stereo --stems.py--> audio/stem_0_tenor1.wav, stem_1_lead.wav, stem_2_baritone.wav, stem_3_bass.wav
each stem   --Basic Pitch--> work/stem_<n>_post.npz (pitch salience of one singer)
taps --tap_beats.py--> work/beats_tapped.txt --align_beats.py--> work/beats.txt (beat map)
stem saliences + beat map --transcribe.py--> work/voices.json (4 singers on an eighth-note grid)
voices.json --tune_match.py--> how much of the known tune each part carries (a check, no output file)
voices.json + lyrics.txt --write_ly.py--> score/god_rest_ye.ly   <- THE EDITABLE INTERMEDIATE
.ly --LilyPond--> score/god_rest_ye.pdf + .midi
.midi + beat map --compare_audio.py--> score/compare.wav (score synthesized over the recording)
```

- `./render.sh [parts] [from] [to] [stem]`: the edit, render and listen loop (LilyPond, then compare.wav).
  `./render.sh 3` = Bass only against the recording; `./render.sh 1 40 60` = Lead, 0:40–1:00;
  `./render.sh 1 40 60 stem` = the Lead against **his own stem** (the other singers turned down).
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
| `detect_notes.py` | Runs Basic Pitch (60–700 Hz, onset 0.5, frame 0.3, min note 80 ms) on the mix or on a stem. Saves the posteriorgrams (`note`, `onset`, `contour`; ~86 frames/s), which the transcriber uses instead of Basic Pitch's own note list. `--cents -17` shifts the audio to concert pitch first. Frame times come from Basic Pitch's `model_frames_to_time` (see "Timing bug"). |
| `stems.py` | Splits the stereo mix into one "focus" stem per singer by stereo position (details below). `--calibrate` re-measures each part's position from `work/voices.json`. |
| `tap_beats.py` | Terminal tap tool: plays the song with `afplay`, records SPACE presses. Must run in its own terminal tab (raw keyboard input), not via `!` in Claude Code. |
| `align_beats.py` | Finds the global tap latency, smooths jitter, extrapolates missed beats, `--append` adds hand-placed beats. |
| `salience.py` | Shared helpers: slot grid from the beat map, per-slot salience (MIDI 36–76) of the mix and of the stems, `PITCH_LEAD`. |
| `transcribe.py` | One Viterbi per singer over his own stem (details below). `--pitch-order` runs the first-pass joint beam search on the mono mix. |
| `tune_match.py` | Scores each part against the known tune, verse by verse, and reports whether the pitch data is in step with the beat grid. The only objective check available; use it after any change to detection or tracking. |
| `write_ly.py` | Writes the LilyPond file (layout details below). |
| `compare_audio.py` | Maps LilyPond MIDI back onto real time via the beat map, synthesizes, mixes with the original. |
| `overlay.py` | Diagnostic (`work/ov_*.png`): one panel per singer, his line over the salience of his own stem. A line with nothing dark under it has no evidence of its own. `--mix` gives the old single panel over the full mix. |
| `pianoroll.py`, `cqt_view.py`, `beatsync_view.py`, `slot_dump.py`, `summarize_notes.py`, `tuning_tempo.py`, `pan_analysis.py`, `find_verses.py` | Analysis tools used while working out the song's structure (see below). |

---

## What we learned about the recording

- **Group/voicing:** an all-male group, so the parts are TTBB, labelled Tenor 1 / Lead / Baritone /
  Bass. Close voicing in the low register is the hardest case for pitch detection: overtones overlap,
  and two singers on one pitch look like one note.
- **Stereo (corrected in the second pass):** each singer **does** have his own stereo position. The
  first pass looked at a pan histogram of the whole mix, which is broad because four positions overlap
  and chord tones share harmonics; measured per note (on harmonics no other note shares) the positions
  separate. As rho = share of the energy in the right channel (0 = hard left, 1 = hard right):
  **Tenor 1 0.06, Lead 0.34, Bass 0.66, Baritone 0.93** (in dB right/left: about −12, −3, +3, +11).
  The Lead's value is confirmed by his solo in verse 2 (tight around 0.34); an unsupervised 4-cluster
  fit of the mix gives 0.11 / 0.36 / 0.60 / 0.91. The left and right channels correlate only 0.57.
  The positions are level differences, roughly constant over frequency, with a small phase difference
  (about 19° for the Lead) and some stereo reverb, so a single cell's rho is noisy (spread about 0.1).
- **Tuning/key:** consistently about 17 cents flat of A440 across the song (no drift). Because Basic
  Pitch thinks in A440 semitones, flat notes with a slide from below leaned into the semitone below;
  detection now runs on audio shifted up 17 cents (`detect_notes.py --cents -17`), which moved the
  Lead's tune match from 82% to 85%. The pitch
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
  - First-pass melody-in-Lead match (lines 1–2): v1 47%, v2 77%, v3 45%, v4 16%, v5 23%. The collapse
    in verses 4–5 was the timing bug below, not the arrangement: with it fixed, the Lead carries the
    tune in every verse (78–93% of its quarter notes).
  - What the stems show of the arrangement (to confirm by ear): verse 1, Tenor 1 moves in parallel
    above the tune rather than holding E♭4; verse 4 lines 1–2, the Lead sings the tune over three
    drones (Tenor 1 E♭4, Baritone B♭2, Bass E♭2); **verse 5 lines 1–2 look like a unison** (the tune
    shows in the Lead, Baritone and Bass stems, there are no low bass notes, and the Tenor 1 stem is
    nearly empty).
- **Timing bug (found and fixed in the second pass):** `detect_notes.py` computed frame times as
  `n × hop / sample rate`. Basic Pitch's windows overlap, so its frames are about 0.5% shorter than
  that; the pitch data ran progressively late against the audio and the beat map, by 0 ms at the start
  and 530 ms (a whole tap) at the end. Measured lag per 10 s: 0, 75, 110, 170, 225, 270, 325, 400, 415,
  490, 530 ms; with Basic Pitch's own `model_frames_to_time` it is within ±20 ms throughout. This is
  why verses 3–5 were the least reliable, why `find_verses.py` put verses 4 and 5 at taps 122.0 and
  162.0 instead of 121.5 and 161.5, and why lyrics drifted. The 20-bars-per-verse structure stands.
- **Pitch arrives before the beat:** the beat map marks where a syllable reaches full loudness. The new
  pitch is in place about 45 ms earlier (solo, verse 2) and the last ~80 ms of a note is already the
  slide to the next. Slots are therefore read `PITCH_LEAD = 0.10` s early (`salience.py`), which puts
  the slide at the start of the slot where it is skipped. Tune match by lead: 0 s 47%, 0.05 s 73%,
  0.09–0.12 s 81–82% (before the tuning shift).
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

## The stems (`stems.py`)

- For one voice, rho = R / (L + R) is the same at every harmonic, whatever the note. Each
  time-frequency cell of the mix (STFT 4096/512, rho smoothed over 5 frames) is shared among the four
  singers by how close its rho is to each singer's position (Gaussian, sigma 0.09), and each stem is
  resynthesized from his share, listening in his direction.
- The result is not a clean separation, but each stem is close to a single line: in the solo, 82% of the
  energy lands in the Lead stem and 0% in the Baritone's. Basic Pitch on a stem is nearly a monophonic
  problem.
- What leaks: where two singers share a harmonic the cell shows a rho in between, and goes to whoever
  sits there. A Lead + Baritone unison lands on the Bass's position; a note an octave above another
  singer shares all its harmonics with him and can vanish from its own stem; a unison of all four
  smears over every stem.
- The stems are also for listening: `audio/stem_<n>_<part>.wav`, or `./render.sh <part> <from> <to> stem`.

## The transcriber (`transcribe.py`)

- **Parts are singers.** Each singer gets his own exact Viterbi over (pitch or rest) per eighth-note
  slot, on the salience of his own stem. There is no pitch-order constraint, so a line stays with its
  singer when parts cross, and a bass overtone (which carries the bass's stereo position) cannot be
  taken for another part's note.
- **Salience:** as before, 0.5 × Basic Pitch `contour` (max over its 3 sub-bins per semitone) +
  0.5 × `note`, averaged over each slot, skipping the first 30%, minus a floor of 0.1; stems are scaled
  to a common level.
- **Evidence for singer v on pitch p:** his stem's salience, in full where his stem is the loudest of the
  four on that pitch and discounted where another stem is louder (`own`), plus the full mix at low
  weight (`mix = 0.25`), so that a singer with nothing of his own doubles a note that is sounding.
- **Costs** (unchanged in kind): reward for claimed evidence above `claim`; hard and comfortable range
  per singer (`SINGER_RANGES`, wider than the first pass's bands); leap costs; note changes cheap on
  quarter boundaries and expensive on off-beat eighths; key prior; first eighth of each quarter
  weighted 0.6.
- **Rests / unisons:** `SOLOS = [(41.5, 57.5, {1})]` still lists the only places where parts rest.
  `UNISON = [(161.5, 177.5)]` lists where all four sing one line: it is tracked once on the full mix and
  given to every part at the same octave (drop a part an octave by hand if that is what he sings).
  This entry is an inference from the stems; remove it if the ear disagrees.
- **Repeated notes:** a held pitch is re-struck on a quarter boundary when the singer's own onset map
  shows > 0.35 for that pitch within −80..+60 ms of the beat. Against the tune this catches 24 of 25
  repeated notes and wrongly re-strikes 12 of 33 held ones.
- **How much the labelling changed** (second pass, both methods with the timing fix): the singers'
  lines are strictly out of pitch order in only about 4% of slots (13 short passages), but pitch order
  put about 90 of roughly 1,480 notes in a neighbouring part, among them 49 notes of the tune that it
  gave to Tenor 1 or the Baritone (the Lead's tune match with pitch order and the timing fix is 76%). Most mislabelling comes from shared or missing notes (three distinct
  pitches for four singers), not from true crossings.
- `--pitch-order` keeps the first-pass method: one joint beam search (width 800) over 4-tuples on the
  mono mix, parts kept in non-increasing pitch order, `dup = 0` for doubled notes.

## The LilyPond file (`write_ly.py` output)

- `\language "english"` (ef, bf, fs…), `\key ef \minor`, `\time 2/2`, `\tempo 2 = 110`,
  `\partial 4`.
- **Absolute pitches** (c = C3, c' = middle C, c, = C2), so editing one note never shifts the others.
  B naturals are spelled C♭ (in key).
- One variable per part (`tenorOne`, `lead`, `baritone`, `bass`), one bar per line, each ending
  with `% bar N  m:ss  (tap T)` to find it in the recording. A `% ---- Verse N ----` comment every 20
  bars, and a `sections` skip voice that prints the "Verse N" labels.
- A header comment says how the parts were labelled (singers or pitch order).
- Clean-up while writing: 1-slot isolated notes dropped; gaps of ≤3 slots filled by holding the
  previous note; notes split at bar lines with ties; fermata on the last note.
- Lyrics are only under the Lead (`\lyricsto "lead"`), one block per verse + chorus. Each block is
  padded with `_` skips to resync at the next verse when there are more notes than syllables, and
  warns in a comment when there are fewer.
- Layout: four staves in a ChoirStaff (tenors on treble-8 clef, the others on bass clef), MIDI
  instrument "acoustic grand" (piano, so notes are easy to pick out), `\RemoveEmptyStaves` (the resting staves vanish during the solo after
  the first system). Short names T1 / L / Bar / B.
- `compare_audio.py` starts notes 50 ms early, because measured playback sat ~70 ms behind the
  singers' consonants. Its tone is key-like, not voice-like (no vibrato, instant attack, upper partials
  that die away first, a level that settles so held notes stay audible), to stand apart from the singers.

## Known problems in the second-pass draft

- Wrong neighbour notes from slides remain the most common pitch error (D for E♭, A for B♭), less
  often than before.
- A singer an octave above another singer can vanish (all his harmonics are shared): e.g. the first
  beat of the Lead's held B♭3 over B♭2 in the Baritone and Bass (bars 64 and 68) comes out as A♭3.
- A singer with no evidence of his own is placed on a sounding note by the low-weight mix term; those
  notes are guesses. In `overlay.py` they are the stretches of line with nothing dark underneath.
- Unisons of two or three singers are only partly visible (see "What leaks").
- Spurious re-strikes of held notes and a few missed repeated notes make the Lead's note count differ
  from the syllable count (73–85 notes for 60–61 syllables per verse), so lyrics still drift.
- The breath before the final chord is not notated.
- `find_verses.py`, `slot_dump.py` and `beatsync_view.py` read the salience with their own inline code
  and do not apply `PITCH_LEAD`.

## Open questions for the user
1. Which parts sing words and which sing "Ooh", and where? Then lyrics/"Ooh" go under the right staves.
2. Four staves, or two hymnal-style staves (T1+Lead on one, Bari+Bass on the other)?
3. Is the six-flat spelling (E♭ minor) OK, or six sharps (D♯ minor)?

## Ideas not yet tried
- Octave doubling: when a singer is an octave above another, the lower singer's even harmonics shift
  toward the upper singer's stereo position while the odd ones do not. Compare the two to detect the
  hidden upper note.
- Explain each harmonic jointly instead of masking: for a hypothesis "singer k on pitch p_k", every
  spectral peak's rho must lie between the positions of the singers who have a harmonic there, and the
  split of its energy follows from rho. That would handle shared harmonics and two-singer unisons.
- Use the inter-channel phase as well as the level (the Lead's is about 19°; the others' not measured).
- Use the verse-to-verse repetition (especially the choruses) as a prior where a verse is unclear.
- A monophonic tracker (pYIN, CREPE) on each stem instead of Basic Pitch.
- If detection is still the bottleneck: Melodyne (polyphonic, with a correction GUI, paid), or research
  models trained on vocal quartets (Cuesta et al., multi-F0 estimation + voice assignment for SATB).
- Ruled out: Demucs-style separation (doesn't split individual voices); speech-to-text for lyrics (the
  lyrics are known, and it can't attribute words to parts).

## Environment notes
- A local hook rejects `cd` into the current working directory; run commands from the project root
  without `cd`, or `cd` into a subfolder inside a subshell.
- `work/` holds intermediate data and diagnostic PNGs; `audio/` the extracted WAVs and the stems. Both
  can be regenerated with `./pipeline.sh` (each Basic Pitch run is skipped if its `_post.npz` exists;
  delete `work/*_post.npz` after changing `detect_notes.py` or `stems.py`). Five Basic Pitch runs take
  about three minutes.
