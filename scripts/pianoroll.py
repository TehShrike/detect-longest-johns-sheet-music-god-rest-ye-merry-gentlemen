"""Render the Basic Pitch note posteriorgram (plus detected notes) as a piano-roll PNG.
usage: pianoroll.py work/raw out.png START END"""
import sys, csv, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, librosa
base, out, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
d = np.load(base + "_post.npz")
times, note = d["times"], d["note"]          # note: frames x 88 (MIDI 21..108)
sel = (times >= t0) & (times < t1)
lo, hi = 36, 76                                # C2..E5
img = note[sel][:, lo - 21:hi - 21 + 1].T
fig, ax = plt.subplots(figsize=(max(12, (t1 - t0) * 0.9), 9))
ax.imshow(img, origin="lower", aspect="auto", cmap="Greys",
          extent=[t0, t1, lo - 0.5, hi + 0.5], vmin=0, vmax=1)
for r in csv.DictReader(open(base + "_notes.csv")):
    s, e, m = float(r["start"]), float(r["end"]), int(r["midi"])
    if e > t0 and s < t1:
        ax.add_patch(plt.Rectangle((s, m - 0.4), e - s, 0.8, fill=False, ec="red", lw=0.8))
ax.set_yticks(range(lo, hi + 1))
ax.set_yticklabels([librosa.midi_to_note(m, unicode=False) for m in range(lo, hi + 1)], fontsize=7)
ax.set_xticks(np.arange(np.ceil(t0), t1, 1.0))
ax.grid(axis="x", color="steelblue", alpha=0.3)
for m in range(lo, hi + 1):
    if m % 12 == 3: ax.axhline(m, color="orange", alpha=0.25, lw=0.6)   # D# lines
ax.set_xlabel("seconds")
plt.tight_layout(); plt.savefig(out, dpi=80)
