"""Histogram of stereo pan position, weighted by energy, to see if singers are panned."""
import sys, numpy as np, librosa
y, sr = librosa.load(sys.argv[1], sr=22050, mono=False)
L = librosa.stft(y[0], n_fft=4096, hop_length=1024)
R = librosa.stft(y[1], n_fft=4096, hop_length=1024)
freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
band = (freqs > 70) & (freqs < 1500)
aL, aR = np.abs(L[band]), np.abs(R[band])
pan = (aR - aL) / (aR + aL + 1e-9)          # -1 = hard left, +1 = hard right
w = (aL**2 + aR**2)
hist, edges = np.histogram(pan.ravel(), bins=41, range=(-1, 1), weights=w.ravel())
hist = hist / hist.max()
for h, e0, e1 in zip(hist, edges[:-1], edges[1:]):
    print(f"{(e0+e1)/2:+.2f} {'#' * int(h * 60)}")
