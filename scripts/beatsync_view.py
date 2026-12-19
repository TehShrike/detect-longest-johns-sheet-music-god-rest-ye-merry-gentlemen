"""Beat-synchronous view of Basic Pitch salience: one column per eighth note.
usage: beatsync_view.py work/raw work/beats.txt out.png FIRST_BEAT LAST_BEAT [note|contour]"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, librosa
base, beats_path, out = sys.argv[1:4]
b0, b1 = int(sys.argv[4]), int(sys.argv[5])
kind = sys.argv[6] if len(sys.argv) > 6 else "mix"
d = np.load(base + "_post.npz"); times = d["times"]
beats = np.loadtxt(beats_path)
if kind == "mix":
    c = d["contour"]; sal = 0.5 * c.reshape(c.shape[0], 88, 3).max(axis=2) + 0.5 * d["note"]
    to_midi = lambda i: 21 + i
elif kind == "note":
    sal = d["note"]                                   # 88 bins, MIDI 21..
    to_midi = lambda i: 21 + i
else:
    c = d["contour"]                                  # 264 bins, 3/semitone, MIDI 21..
    sal = c.reshape(c.shape[0], 88, 3).max(axis=2)
    to_midi = lambda i: 21 + i
# eighth-note slot edges
edges = []
for i in range(len(beats) - 1):
    edges += [beats[i], (beats[i] + beats[i + 1]) / 2]
edges.append(beats[-1])
edges = np.array(edges)
lo, hi = 37, 74
cols = []
s0, s1 = 2 * (b0 - 1), 2 * (b1 - 1)
for k in range(s0, min(s1, len(edges) - 1)):
    a, b = edges[k], edges[k + 1]
    a2 = a + 0.25 * (b - a)                           # skip the attack/slide
    m = (times >= a2) & (times < b)
    cols.append(np.maximum(sal[m].mean(axis=0) - 0.1, 0) if m.any() else np.zeros(sal.shape[1]))
img = np.array(cols).T[lo - 21:hi - 21 + 1]
fig, ax = plt.subplots(figsize=(max(10, len(cols) * 0.22), 8))
ax.imshow(img, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=np.percentile(img, 99.5),
          extent=[-0.5, len(cols) - 0.5, lo - 0.5, hi + 0.5])
ax.set_yticks(range(lo, hi + 1))
ax.set_yticklabels([librosa.midi_to_note(m, unicode=False) for m in range(lo, hi + 1)], fontsize=7)
ax.set_xticks(range(0, len(cols), 2))
ax.set_xticklabels([str(b0 + i // 2) for i in range(0, len(cols), 2)], fontsize=6, rotation=90)
for x in range(0, len(cols), 8):
    ax.axvline(x - 0.5, color="steelblue", alpha=0.35, lw=0.8)
for m in range(lo, hi + 1):
    if m % 12 == 3: ax.axhline(m, color="orange", alpha=0.3, lw=0.6)
ax.set_xlabel("beat number (tapped)")
plt.tight_layout(); plt.savefig(out, dpi=80)
