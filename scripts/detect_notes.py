"""Run Spotify Basic Pitch on an audio file.

Writes:
  <out>.mid          raw polyphonic MIDI (all voices mixed)
  <out>_notes.csv    one row per detected note: start,end,midi,name,amplitude
  <out>_post.npz     frame-level posteriorgrams (note, onset, contour) + frame times
"""
import sys, csv, numpy as np, librosa
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH

src, out = sys.argv[1], sys.argv[2]
model_output, midi_data, note_events = predict(
    src, ICASSP_2022_MODEL_PATH,
    onset_threshold=0.5, frame_threshold=0.3,
    minimum_note_length=80,            # ms
    minimum_frequency=60, maximum_frequency=700,   # men's voices: ~B1..F5
    melodia_trick=True,
)
midi_data.write(out + ".mid")
with open(out + "_notes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["start", "end", "midi", "name", "amplitude"])
    for start, end, pitch, amp, _bends in sorted(note_events, key=lambda n: (n[0], n[2])):
        w.writerow([f"{start:.3f}", f"{end:.3f}", pitch, librosa.midi_to_note(pitch), f"{amp:.3f}"])
n_frames = model_output["note"].shape[0]
from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP
times = np.arange(n_frames) * FFT_HOP / AUDIO_SAMPLE_RATE
np.savez_compressed(out + "_post.npz", times=times, **model_output)
print(f"{len(note_events)} notes; posteriorgram shapes:", {k: v.shape for k, v in model_output.items()})
