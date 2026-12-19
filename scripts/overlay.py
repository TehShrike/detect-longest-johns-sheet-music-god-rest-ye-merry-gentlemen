"""Draw the transcribed voices over the slot salience.  usage: overlay.py FIRST_TAP LAST_TAP out.png [--mix]

With the focus stems present (scripts/stems.py): one panel per singer, his line (colour) over the salience of
his own stem, the other three lines in thin grey. A line with no dark cells under it has no evidence in that
singer's stem (he is doubling a note, or hidden an octave above another singer).
--mix (or no stems): one panel, all four lines over the salience of the full mix; unison parts hide each other.
"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, librosa
sys.path.insert(0, "scripts")
from salience import load_post, slot_salience, stem_salience, have_stems, LO, HI
t0, t1, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
J = json.load(open("work/voices.json")); per = J["per_tap"]; edges = np.array(J["edges"])
s0, s1 = (t0 - 1) * per, min((t1 - 1) * per, len(edges) - 1)
colors = ["tab:red", "tab:green", "tab:blue", "tab:purple"]
names = ["Tenor 1", "Lead", "Baritone", "Bass"]
use_stems = have_stems() and "--mix" not in sys.argv
if use_stems:
    stems, mix = stem_salience(edges)
    panels = [(stems[v], [v]) for v in range(4)]
else:
    panels = [(slot_salience(*load_post(), edges), [0, 1, 2, 3])]
fig, axs = plt.subplots(len(panels), 1, figsize=(max(12, (s1 - s0) * 0.12), 6.5 * len(panels) if use_stems else 8), squeeze=False)
for ax, (S, own) in zip(axs[:, 0], panels):
    ax.imshow(S[s0:s1].T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=np.percentile(S, 99.5),
              extent=[s0 - 0.5, s1 - 0.5, LO - 0.5, HI + 0.5])
    for v, seq in enumerate(J["voices"]):
        mine = v in own
        for t in range(s0, s1):
            m, att = seq[t]
            if m is None: continue
            y = m + ((v - 1.5) * 0.12 if not use_stems else 0)
            ax.plot([t - 0.45, t + 0.45], [y] * 2, color=colors[v] if mine else "0.55", lw=3 if mine else 1,
                    alpha=0.8 if mine else 0.6, solid_capstyle="butt", zorder=3 if mine else 2)
            if att and mine: ax.plot(t - 0.45, y, "|", color=colors[v], ms=9)
    ax.set_yticks(range(LO, HI + 1)); ax.set_yticklabels([librosa.midi_to_note(m, unicode=False) for m in range(LO, HI + 1)], fontsize=7)
    ax.set_xticks(range(s0, s1, per)); ax.set_xticklabels([str(t0 + i) for i in range(0, (s1 - s0) // per + 1)][:len(range(s0, s1, per))], fontsize=7)
    for x in range(s0, s1, 2 * per): ax.axvline(x - 0.5, color="steelblue", alpha=0.3)   # bar lines (bars start on even taps)
    ax.set_title(f"{names[own[0]]}: his line over his own stem (grey = the other parts);  x = tap number" if use_stems
                 else "red=T1  green=Lead  blue=Bari  purple=Bass;  x = tap number", fontsize=10, loc="left")
plt.tight_layout(); plt.savefig(out, dpi=80 if not use_stems else 60)
