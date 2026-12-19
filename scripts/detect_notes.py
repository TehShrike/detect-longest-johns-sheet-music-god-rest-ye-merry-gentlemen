"""Run Spotify Basic Pitch on an audio file.

usage: detect_notes.py IN.wav OUT_BASE [--cents N]

  --cents N   the recording's tuning relative to A440, in cents (this song: -17). The audio is shifted to
              concert pitch before detection (by resampling; the times are mapped back), so that sung notes
              fall in the middle of Basic Pitch's semitone bins instead of leaning into the semitone below.

Writes:
  <out>.mid          raw polyphonic MIDI (all voices mixed)
  <out>_notes.csv    one row per detected note: start,end,midi,name,amplitude
  <out>_post.npz     frame-level posteriorgrams (note, onset, contour) + frame times
"""
import sys, os, csv, tempfile, numpy as np, librosa, soundfile as sf
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.note_creation import model_frames_to_time

src, out = sys.argv[1], sys.argv[2]
cents = float(sys.argv[sys.argv.index("--cents") + 1]) if "--cents" in sys.argv else 0.0
stretch = 2 ** (-cents / 1200)         # > 1 for a flat recording: play it this much faster to reach concert pitch
if cents:
    y, sr = librosa.load(src, sr=None, mono=True)
    tmp = os.path.join(tempfile.mkdtemp(), "concert_pitch.wav")
    sf.write(tmp, librosa.resample(y, orig_sr=sr * stretch, target_sr=sr), sr)
    src = tmp
model_output, midi_data, note_events = predict(
    src, ICASSP_2022_MODEL_PATH,
    onset_threshold=0.5, frame_threshold=0.3,
    minimum_note_length=80,            # ms
    minimum_frequency=60, maximum_frequency=700,   # men's voices: ~B1..F5
    melodia_trick=True,
)
if cents:
    os.remove(src)
    for inst in midi_data.instruments:              # back to the recording's own clock
        for n in inst.notes:
            n.start *= stretch; n.end *= stretch
midi_data.write(out + ".mid")
with open(out + "_notes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["start", "end", "midi", "name", "amplitude"])
    for start, end, pitch, amp, _bends in sorted(note_events, key=lambda n: (n[0], n[2])):
        w.writerow([f"{start * stretch:.3f}", f"{end * stretch:.3f}", pitch, librosa.midi_to_note(pitch), f"{amp:.3f}"])
n_frames = model_output["note"].shape[0]
# Frame times must come from Basic Pitch itself. Its windows overlap, so a frame is slightly shorter than
# FFT_HOP / sample rate; the naive n * hop / sr runs ~0.5% slow (0.5 s late by the end of this song).
times = model_frames_to_time(n_frames) * stretch
np.savez_compressed(out + "_post.npz", times=times, **model_output)
print(f"{len(note_events)} notes; posteriorgram shapes:", {k: v.shape for k, v in model_output.items()})
