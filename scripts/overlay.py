"""Draw the transcribed voices over the slot salience.  usage: overlay.py FIRST_TAP LAST_TAP out.png"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, librosa
sys.path.insert(0, "scripts")
from salience import load_post, slot_salience, LO, HI
t0, t1, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
J = json.load(open("work/voices.json")); per = J["per_tap"]; edges = np.array(J["edges"])
times, sal = load_post()
s0, s1 = (t0 - 1) * per, min((t1 - 1) * per, len(edges) - 1)
S = slot_salience(times, sal, edges[s0:s1 + 1])
fig, ax = plt.subplots(figsize=(max(12, (s1 - s0) * 0.12), 8))
ax.imshow(S.T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=np.percentile(S, 99.5),
          extent=[s0 - 0.5, s1 - 0.5, LO - 0.5, HI + 0.5])
colors = ["tab:red", "tab:green", "tab:blue", "tab:purple"]
for v, seq in enumerate(J["voices"]):
    for t in range(s0, s1):
        m, att = seq[t]
        if m is None: continue
        ax.plot([t - 0.45, t + 0.45], [m + (v - 1.5) * 0.12] * 2, color=colors[v], lw=3, alpha=0.8, solid_capstyle="butt")
        if att: ax.plot(t - 0.45, m + (v - 1.5) * 0.12, "|", color=colors[v], ms=9)
ax.set_yticks(range(LO, HI + 1)); ax.set_yticklabels([librosa.midi_to_note(m, unicode=False) for m in range(LO, HI + 1)], fontsize=7)
ax.set_xticks(range(s0, s1, per)); ax.set_xticklabels([str(t0 + i) for i in range(0, (s1 - s0) // per + 1)][:len(range(s0, s1, per))], fontsize=7)
for x in range(s0, s1, 2 * per): ax.axvline(x - 0.5, color="steelblue", alpha=0.3)   # bar lines (bars start on even taps)
ax.set_title("red=T1  green=Lead  blue=Bari  purple=Bass;  x = tap number")
plt.tight_layout(); plt.savefig(out, dpi=80)
