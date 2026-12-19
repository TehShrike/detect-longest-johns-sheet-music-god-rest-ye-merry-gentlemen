"""Shared helpers: grid of slots from the beat map, and per-slot pitch salience."""
import numpy as np

LO, HI = 36, 76          # MIDI range considered: C2..E5

def load_post(base="work/raw"):
    d = np.load(base + "_post.npz")
    c = d["contour"]
    sal = 0.5 * c.reshape(c.shape[0], 88, 3).max(axis=2) + 0.5 * d["note"]
    return d["times"], sal

def slot_edges(beats, per_tap=4):
    edges = []
    for a, b in zip(beats[:-1], beats[1:]):
        edges += [a + (b - a) * k / per_tap for k in range(per_tap)]
    edges.append(beats[-1])
    return np.array(edges)

def slot_salience(times, sal, edges, floor=0.1, skip=0.3):
    """Mean salience per slot over MIDI LO..HI (skipping the first part of each slot, where slides happen)."""
    out = np.zeros((len(edges) - 1, HI - LO + 1))
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (times >= a + skip * (b - a)) & (times < b)
        if m.any():
            out[k] = np.maximum(sal[m][:, LO - 21:HI - 21 + 1].mean(0) - floor, 0)
    return out
