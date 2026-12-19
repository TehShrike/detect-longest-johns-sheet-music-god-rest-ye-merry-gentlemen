"""Find where each verse starts by sliding the verse-2 melody (pitch classes, per half-tap) across the song."""
import numpy as np, librosa
d = np.load("work/raw_post.npz"); times = d["times"]
c = d["contour"]; sal = 0.5 * c.reshape(c.shape[0], 88, 3).max(axis=2) + 0.5 * d["note"]
beats = np.loadtxt("work/beats.txt")
# half-tap slots
edges = np.sort(np.concatenate([beats, (beats[:-1] + beats[1:]) / 2]))
S = []
for a, b in zip(edges[:-1], edges[1:]):
    m = (times >= a + 0.3 * (b - a)) & (times < b)
    S.append(np.maximum(sal[m].mean(0) - 0.12, 0))
S = np.array(S)                                   # slots x 88
chroma = np.zeros((len(S), 12))
for i in range(88):
    chroma[:, (21 + i) % 12] += S[:, i]
chroma /= chroma.sum(1, keepdims=True) + 1e-9
# melody of the first two lines, per half-tap, starting at the pickup ("God" = tap 41b)
names = "D# D# A# A# G# F# F D# C# D# F F# G# A# A# A# D# D# A# A# G# F# F D# C# D# F F# G# G# A#".split()
tmpl = [librosa.note_to_midi(n + "3") % 12 for n in names]
L = len(tmpl)
score = np.array([np.mean([chroma[s + k, tmpl[k]] for k in range(L)]) for s in range(len(S) - L)])
slot_to_tap = lambda s: 1 + s / 2
order = np.argsort(score)[::-1]
picked = []
for s in order:
    if all(abs(s - p) > 20 for p in picked):
        picked.append(s)
    if len(picked) == 8: break
for s in sorted(picked):
    print(f"start slot {s:4d} = tap {slot_to_tap(s):6.1f}  ({edges[s]:6.2f}s)  score {score[s]:.3f}")
print("median score", np.median(score))
