"""Split the stereo mix into four "focus" stems, one per singer, by stereo position.

The recording places each singer at his own left/right position (Tenor 1 far left, Lead a little left,
Bass a little right, Baritone far right). For a single voice, the share of its energy that sits in the
right channel,  rho = R / (L + R),  is the same at every harmonic, whatever note is sung. So every
time-frequency cell of the mix can be handed to the singer whose rho it shows. That gives a stem per
singer in which the others are strongly reduced (not removed: where two singers share a harmonic,
the cell shows a rho in between). The stems say WHO sings a note, which pitch order cannot.

usage: stems.py              write audio/stem_<n>_<part>.wav + work/pan.json
       stems.py --calibrate  measure each part's rho from work/voices.json (to check or update PAN)
"""
import sys, json, numpy as np, soundfile as sf, librosa
from scipy.ndimage import uniform_filter

SRC = "audio/song_stereo.wav"
PARTS = ["tenor1", "lead", "baritone", "bass"]          # part order used everywhere: 0 T1, 1 Lead, 2 Bari, 3 Bass
# rho = share of a singer's energy in the right channel (0 = hard left, 0.5 = centre, 1 = hard right).
# Measured from the notes of each part with `stems.py --calibrate`; the Lead also from his solo in verse 2.
PAN = [0.06, 0.34, 0.93, 0.66]
SIGMA = 0.09                                            # spread of rho around a singer's position, per cell
N_FFT, HOP = 4096, 512
SMOOTH = 5                                              # frames (~60 ms) over which a cell's rho is averaged


def spectra():
    y, sr = sf.read(SRC)
    L = librosa.stft(y[:, 0], n_fft=N_FFT, hop_length=HOP)
    R = librosa.stft(y[:, 1], n_fft=N_FFT, hop_length=HOP)
    return y, sr, L, R


def responsibilities(L, R, pan=PAN, sigma=SIGMA):
    """(4, freq, time): how much of each cell belongs to each singer, from the cell's rho."""
    pl = uniform_filter(np.abs(L) ** 2, size=(1, SMOOTH))
    pr = uniform_filter(np.abs(R) ** 2, size=(1, SMOOTH))
    rho = pr / (pl + pr + 1e-20)
    lik = np.exp(-(rho[None] - np.array(pan)[:, None, None]) ** 2 / (2 * sigma ** 2))
    return lik / (lik.sum(0, keepdims=True) + 1e-9)


def unsupervised_positions(L, R):
    """Sanity check that needs no transcription: energy-weighted 4-medians of rho over the strongest
    spectral peaks. Biased toward the centre (shared harmonics), but should bracket PAN."""
    sr = 44100
    f = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    fm = (f > 70) & (f < 3000)
    pl = uniform_filter(np.abs(L[fm]) ** 2, size=(1, SMOOTH)); pr = uniform_filter(np.abs(R[fm]) ** 2, size=(1, SMOOTH))
    p = pl + pr; rho = pr / (p + 1e-20)
    pk = np.zeros_like(p, bool); pk[1:-1] = (p[1:-1] > p[:-2]) & (p[1:-1] > p[2:])
    sel = pk & (p > np.percentile(p, 97))
    x, w = rho[sel], np.sqrt(p[sel])

    def wmed(v, ww):
        o = np.argsort(v); c = np.cumsum(ww[o])
        return v[o][np.searchsorted(c, c[-1] / 2)]
    mu = np.array([0.1, 0.37, 0.63, 0.9])
    for _ in range(40):
        a = np.abs(x[:, None] - mu[None]).argmin(1)
        mu = np.array([wmed(x[a == k], w[a == k]) for k in range(4)])
    return mu


def write_stems():
    y, sr, L, R = spectra()
    resp = responsibilities(L, R)
    p = np.abs(L) ** 2 + np.abs(R) ** 2
    print("unsupervised check, rho of the 4 clusters left to right:", unsupervised_positions(L, R).round(2),
          " (PAN sorted:", sorted(PAN), ")")
    for k, name in enumerate(PARTS):
        l, r = np.sqrt(1 - PAN[k]), np.sqrt(PAN[k])     # listen in the singer's own direction
        x = librosa.istft(resp[k] * (l * L + r * R), hop_length=HOP, length=len(y))
        out = f"audio/stem_{k}_{name}.wav"
        sf.write(out, x / (np.abs(x).max() + 1e-9) * 0.9, sr)
        print(f"wrote {out}  (rho {PAN[k]:.2f}, {100 * (resp[k] * p).sum() / p.sum():.0f}% of the mix energy)")
    json.dump({"parts": PARTS, "rho": PAN, "sigma": SIGMA}, open("work/pan.json", "w"))


def calibrate():
    """For every note in work/voices.json, measure rho on the harmonics that no other part's note shares."""
    y, sr, _, _ = spectra()
    n_fft, hop = 8192, 256                              # finer in frequency: neighbouring harmonics must not merge
    L = librosa.stft(y[:, 0], n_fft=n_fft, hop_length=hop); R = librosa.stft(y[:, 1], n_fft=n_fft, hop_length=hop)
    ft = librosa.frames_to_time(np.arange(L.shape[1]), sr=sr, hop_length=hop); df = sr / n_fft
    J = json.load(open("work/voices.json")); edges = np.array(J["edges"]); V = J["voices"]
    tune = 2 ** (-0.17 / 12)
    got = [[] for _ in range(4)]
    for t in range(1, len(edges) - 1, 2):               # the settled second eighth of every quarter
        a, b = edges[t], edges[t + 1]
        m = (ft >= a + 0.2 * (b - a)) & (ft < b)
        if not m.any():
            continue
        pl = (np.abs(L[:, m]) ** 2).mean(1); pr = (np.abs(R[:, m]) ** 2).mean(1); pm = pl + pr
        f0 = {}
        for v in range(4):
            midi = V[v][t][0]
            if midi is None:
                continue
            f = librosa.midi_to_hz(midi) * tune         # refine the pitch within +-45 cents
            f0[v] = max((f * 2 ** (c / 1200) for c in np.linspace(-45, 45, 31)),
                        key=lambda fc: sum(pm[int(round(h * fc / df))] for h in range(1, 7)))
        for v, f in f0.items():
            num = den = 0.0; used = 0
            for h in range(1, 13):
                fh = h * f
                if fh > 4000:
                    break
                if any(u != v and abs(fh - round(fh / g) * g) < 0.03 * fh for u, g in f0.items()):
                    continue                            # another part has a harmonic here
                i = int(round(fh / df))
                if pm[i - 1:i + 2].max() < 6 * np.median(pm[max(0, i - 12):i + 13]):
                    continue                            # no clear peak
                num += pr[i - 1:i + 2].sum(); den += pm[i - 1:i + 2].sum(); used += 1
            if used >= 2:
                got[v].append(num / den)
    print("rho per part, measured on harmonics no other part shares (current PAN in brackets):")
    for v, name in enumerate(PARTS):
        x = np.array(got[v])
        q = np.percentile(x, [25, 50, 75])
        hist = np.histogram(x, bins=10, range=(0, 1))[0]
        print(f"  {name:>8} [{PAN[v]:.2f}]  n={len(x):3d}  median {q[1]:.2f}  quartiles {q[0]:.2f}-{q[2]:.2f}   "
              f"histogram 0..1: {' '.join(f'{c:3d}' for c in hist)}")


if __name__ == "__main__":
    calibrate() if "--calibrate" in sys.argv else write_stems()
