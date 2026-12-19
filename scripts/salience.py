"""Shared helpers: grid of slots from the beat map, and per-slot pitch salience."""
import os, numpy as np

LO, HI = 36, 76          # MIDI range considered: C2..E5
N_PARTS = 4
# The beat map marks where each syllable reaches full loudness. The pitch of a note is in place before that
# (voiced consonants; in the verse 2 solo the new pitch arrives ~45 ms before the beat), and the last
# ~80 ms of a note is already the slide into the next one. Reading each slot this much EARLY puts the slide
# at the start of the slot, where slot_salience skips it. 0.10 gives the best match with the known tune
# (scripts/tune_match.py); 0.09-0.12 are all close, 0.05 and less are clearly worse.
PITCH_LEAD = 0.10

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

def slot_salience(times, sal, edges, floor=0.1, skip=0.3, lead=None):
    """Mean salience per slot over MIDI LO..HI (skipping the first part of each slot, where slides happen)."""
    lead = PITCH_LEAD if lead is None else lead
    out = np.zeros((len(edges) - 1, HI - LO + 1))
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (times >= a - lead + skip * (b - a)) & (times < b - lead)
        if m.any():
            out[k] = np.maximum(sal[m][:, LO - 21:HI - 21 + 1].mean(0) - floor, 0)
    return out

def have_stems():
    return all(os.path.exists(f"work/stem_{k}_post.npz") for k in range(N_PARTS))

def stem_salience(edges):
    """(4, slots, pitches): per-slot salience of each singer's focus stem (scripts/stems.py), part order
    0 Tenor 1, 1 Lead, 2 Baritone, 3 Bass. The stems differ in level, so each is scaled to the same
    99.5th percentile as the full mix; values are then comparable across stems and with the mix."""
    mix = slot_salience(*load_post(), edges)
    ref = np.percentile(mix, 99.5)
    out = []
    for k in range(N_PARTS):
        s = slot_salience(*load_post(f"work/stem_{k}"), edges)
        out.append(s * ref / (np.percentile(s, 99.5) + 1e-9))
    return np.array(out), mix
