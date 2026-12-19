"""CQT spectrogram view (log-magnitude), 1 bin per semitone, for eyeballing the real harmonics.
usage: cqt_view.py audio.wav out.png START END"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, librosa
src, out, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
y, sr = librosa.load(src, sr=22050, offset=t0, duration=t1 - t0)
fmin = librosa.note_to_hz("C2")
C = np.abs(librosa.cqt(y, sr=sr, hop_length=256, fmin=fmin, n_bins=12 * 4 * 3, bins_per_octave=36, tuning=-0.17))
D = librosa.amplitude_to_db(C, ref=np.max)
fig, ax = plt.subplots(figsize=(max(12, (t1 - t0) * 0.9), 10))
ax.imshow(D, origin="lower", aspect="auto", cmap="magma", vmin=-60, vmax=0,
          extent=[t0, t1, 36 - 1/3, 36 + 48 - 1/3])
ax.set_yticks(range(36, 84)); ax.set_yticklabels([librosa.midi_to_note(m, unicode=False) for m in range(36, 84)], fontsize=7)
ax.set_xticks(np.arange(np.ceil(t0), t1, 1.0)); ax.grid(axis="x", color="cyan", alpha=0.3)
plt.tight_layout(); plt.savefig(out, dpi=80)
