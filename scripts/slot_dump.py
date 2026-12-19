"""Text dump: salience peaks per half-tap (melody quarter note).
usage: slot_dump.py FIRST_TAP LAST_TAP [slots_per_tap]"""
import sys, numpy as np, librosa
d = np.load("work/raw_post.npz"); times = d["times"]
c = d["contour"]; sal = 0.5 * c.reshape(c.shape[0], 88, 3).max(axis=2) + 0.5 * d["note"]
beats = np.loadtxt("work/beats.txt")
t0, t1 = int(sys.argv[1]), int(sys.argv[2]); spt = int(sys.argv[3]) if len(sys.argv) > 3 else 2
for bi in range(t0, t1 + 1):
    a, b = beats[bi - 1], beats[bi]
    cells = []
    for k in range(spt):
        s0 = a + (b - a) * k / spt; s1 = a + (b - a) * (k + 1) / spt
        m = (times >= s0 + 0.3 * (s1 - s0)) & (times < s1)
        v = sal[m].mean(0)
        pk = [i for i in range(1, 87) if v[i] >= v[i-1] and v[i] >= v[i+1] and v[i] > 0.12 and 36 <= 21+i <= 76]
        pk = sorted(pk, key=lambda i: -v[i])[:5]
        pk = sorted(pk, reverse=True)
        cells.append(" ".join(f"{librosa.midi_to_note(21+i, unicode=False):>3}{int(v[i]*10)}" for i in pk))
    print(f"{bi:3d}{'|' if bi % 2 == 0 else ' '} " + " ‖ ".join(f"{c:<30}" for c in cells))
