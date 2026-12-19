"""Clean up a tapped beat map.

1. Find the global latency offset (afplay start-up + human reaction) that best
   lines the taps up with onsets in the audio.
2. Smooth jitter with a running linear fit (tempo is steady, so this is safe).
3. Extrapolate missing beats back toward t=0.

usage: align_beats.py audio.wav taps.txt out_beats.txt [--append t1,t2,...]
"""
import sys, numpy as np, librosa
src, taps_path, out = sys.argv[1:4]
# optional: extra beats (seconds) after the last tap, e.g. for a held final chord: --append 109.6,110.4
append = [float(x) for x in sys.argv[sys.argv.index("--append") + 1].split(",")] if "--append" in sys.argv else []
y, sr = librosa.load(src, sr=22050)
hop = 256
oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median, lag=2)
oenv = oenv / oenv.max()
ft = librosa.frames_to_time(np.arange(len(oenv)), sr=sr, hop_length=hop)
taps = np.loadtxt(taps_path)

def score(offset, times):
    return np.interp(times + offset, ft, oenv).mean()

offsets = np.arange(-0.35, 0.20, 0.005)
# score at beats and at the eighth-note midpoints (both carry note onsets)
mids = (taps[:-1] + taps[1:]) / 2
scores = [score(o, taps) + 0.5 * score(o, mids) for o in offsets]
best = offsets[int(np.argmax(scores))]
print(f"best global offset: {best*1000:+.0f} ms")
print("offset curve:", " ".join(f"{o*1000:+.0f}:{s:.3f}" for o, s in zip(offsets[::5], scores[::5])))
beats = taps + best

# running linear fit over +-W beats to remove jitter
W = 4
idx = np.arange(len(beats))
smooth = np.empty_like(beats)
for i in idx:
    lo, hi = max(0, i - W), min(len(beats), i + W + 1)
    a, b = np.polyfit(idx[lo:hi], beats[lo:hi], 1)
    smooth[i] = a * i + b
resid = beats - smooth
# where the tempo really changes (e.g. a ritardando) the linear fit is wrong: keep the raw tap there
keep_raw = np.abs(resid) > 0.06
smooth[keep_raw] = beats[keep_raw]
print(f"kept raw taps at beats {list(np.where(keep_raw)[0] + 1)} (tempo change)")
print(f"tap jitter removed: rms {np.sqrt((resid**2).mean())*1000:.0f} ms, max {np.abs(resid).max()*1000:.0f} ms")

# extrapolate backwards to the start of the audio
period0 = np.median(np.diff(smooth[:9]))
pre = []
t = smooth[0] - period0
while t > -0.05:
    pre.insert(0, t); t -= period0
beats = np.concatenate([pre, smooth, append])
if append: print(f"appended {len(append)} beat(s) after the last tap: {append}")
print(f"added {len(pre)} beat(s) before the first tap: {[round(p, 3) for p in pre]}")
np.savetxt(out, beats, fmt="%.3f")
print(f"wrote {len(beats)} beats to {out}")
