import sys, numpy as np, librosa
y, sr = librosa.load(sys.argv[1], sr=22050)
print("overall tuning offset (fraction of a semitone):", round(float(librosa.estimate_tuning(y=y, sr=sr, n_fft=4096)), 3))
seg = 20 * sr
for i in range(0, len(y), seg):
    t = librosa.estimate_tuning(y=y[i:i+seg], sr=sr, n_fft=4096)
    print(f"  {i//sr:4d}s  tuning {t:+.2f}")
oenv = librosa.onset.onset_strength(y=y, sr=sr)
tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=sr)
print("librosa tempo estimate:", np.round(tempo, 1))
for st in (60, 120):
    t = librosa.feature.tempo(onset_envelope=oenv, sr=sr, start_bpm=st, aggregate=None)
    print(f"  local tempo (start_bpm={st}) median:", round(float(np.median(t)), 1))
