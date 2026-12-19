"""Turn the Basic Pitch salience + the beat map into four voice lines on an eighth-note grid.

Grid: the tapped beat is a half note (2/2 time); 4 slots per tap = eighth notes.
Voices are labelled by pitch order, top to bottom: 0 Tenor 1, 1 Lead, 2 Baritone, 3 Bass.
A beam-search Viterbi picks, for every slot, a 4-tuple of pitches (or rests) that
  * claims the strongest salience peaks (a voice only sings where there is evidence),
  * keeps each voice inside its range and moving smoothly,
  * prefers note changes on quarter-note boundaries.

usage: transcribe.py   (reads work/raw_post.npz, work/beats.txt; writes work/voices.json)
"""
import sys, json, itertools, numpy as np
sys.path.insert(0, "scripts")
from salience import load_post, slot_edges, slot_salience, LO, HI

PER_TAP = 4
REST = -1
# (hard_lo, core_lo, core_hi, hard_hi) in MIDI
RANGES = np.array([
    (54, 58, 66, 70),   # Tenor 1   F#3..A#4, comfortable A#3..F#4
    (49, 51, 59, 64),   # Lead      C#3..E4,  comfortable D#3..B3
    (42, 46, 54, 58),   # Baritone  F#2..A#3, comfortable A#2..F#3
    (36, 39, 46, 50),   # Bass      C2..D3,   comfortable D#2..A#2
])
# Where only some parts sing: (first tap, last tap, parts that sing). Everywhere else all four
# parts sing all the time, and a part with no pitch of its own doubles another part (unison).
SOLOS = [(41.5, 57.5, {1})]          # verse 2, lines 1-2: Lead alone
W = dict(
    claim=0.04,         # a pitch must have more salience than this to be worth giving its own part
    dup=0.0,            # extra cost of a part doubling another part's pitch (unison)
    range=0.04,         # per semitone outside the comfortable range
    leap=0.012,         # per semitone of melodic motion
    big_leap=0.05,      # extra per semitone beyond a 5th
    change_on=0.01,     # changing note on a quarter-note boundary
    change_off=0.10,    # changing note on an off-beat eighth
    toggle=0.08,        # starting or stopping (rest <-> note)
)
# Key prior (E-flat minor): extra cost for a voice on a pitch class outside the key.
# Index = pitch class (0 = C). D natural is the leading tone, so only lightly penalised.
KEY_COST = np.array([0.05, 0, 0.015, 0, 0.06, 0, 0, 0.05, 0, 0.06, 0, 0])
# The first eighth of each quarter often holds the singer's slide into the note; trust it less.
FIRST_EIGHTH_WEIGHT = 0.6
BEAM = 800
MAX_PEAKS = 7

def peaks(v, thr=0.02):
    idx = [i for i in range(len(v)) if v[i] > thr and (i == 0 or v[i] >= v[i-1]) and (i == len(v)-1 or v[i] >= v[i+1])]
    return sorted(idx, key=lambda i: -v[i])[:MAX_PEAKS]

def emission(St, states):
    """St: salience for this slot (P,), states: (K,4) pitch indices or REST."""
    snd = states != REST
    val = np.where(snd, St[np.clip(states, 0, None)], 0.0)
    # a voice is a duplicate if an earlier (higher) voice sings the same pitch
    dup = np.zeros_like(snd)
    for v in range(1, 4):
        for u in range(v):
            dup[:, v] |= snd[:, v] & (states[:, v] == states[:, u])
    c = -((val - W["claim"]) * (snd & ~dup)).sum(1)
    c += W["dup"] * dup.sum(1)
    m = states + LO
    below = np.maximum(RANGES[:, 1][None] - m, 0); above = np.maximum(m - RANGES[:, 2][None], 0)
    c += W["range"] * ((below + above) * snd).sum(1)
    c += (KEY_COST[np.clip(m, 0, None) % 12] * snd).sum(1)
    return c

def transition(pos, prev, cur):
    """(B,4) x (K,4) -> (B,K) cost."""
    c = np.zeros((len(prev), len(cur)))
    change = W["change_off"] if pos else W["change_on"]
    for v in range(4):
        a = prev[:, v][:, None]; b = cur[:, v][None, :]
        same = a == b
        tog = (a == REST) != (b == REST)
        d = np.abs(a - b)
        leap = W["leap"] * d + W["big_leap"] * np.maximum(d - 7, 0)
        c += np.where(same, 0.0, np.where(tog, W["toggle"], leap) + change)
    return c

def main():
    times, sal = load_post()
    beats = np.loadtxt("work/beats.txt")
    edges = slot_edges(beats, PER_TAP)
    S = slot_salience(times, sal, edges)
    n, P = S.shape
    S[0::2] *= FIRST_EIGHTH_WEIGHT          # even slots = first eighth of a quarter note
    pk = [set(peaks(S[t])) for t in range(n)]
    cands = [sorted(pk[t] | (pk[t-1] if t else set()) | (pk[t+1] if t < n-1 else set())) for t in range(n)]

    def singing(t):
        """Which parts must sing in slot t (the rest must rest)."""
        tap = 1 + t / PER_TAP
        for a, b, who in SOLOS:
            if a <= tap < b:
                return who
        return {0, 1, 2, 3}

    def allowed(t, st):
        who = singing(t)
        ok = np.ones(len(st), bool)
        for v in range(4):
            ok &= (st[:, v] != REST) if v in who else (st[:, v] == REST)
        for v in range(4):              # sounding parts in non-increasing pitch order (unison allowed)
            for u in range(v):
                ok &= ~((st[:, u] != REST) & (st[:, v] != REST) & (st[:, u] < st[:, v]))
        return ok

    def states_for(t):
        who = singing(t)
        opts = []
        for v in range(4):
            if v not in who:
                opts.append([REST]); continue
            lo, _, _, hi = RANGES[v]
            inr = [p for p in cands[t] if lo <= p + LO <= hi]
            top = [int(i) for i in np.argsort(S[t, lo - LO:hi - LO + 1])[::-1][:3] + (lo - LO)]
            opts.append(sorted(set(inr + top)))
        st = np.array(list(itertools.product(*opts)), dtype=int)
        return st[allowed(t, st)]

    cur = states_for(0)
    cost = emission(S[0], cur)
    back, hist = [], [cur]
    for t in range(1, n):
        keep = np.argsort(cost)[:BEAM]
        prev, pcost = hist[-1][keep], cost[keep]
        holds = prev[allowed(t, prev)]                      # parts may also just hold their notes
        cand = np.unique(np.vstack([states_for(t), holds]), axis=0)
        tot = pcost[:, None] + transition(t % 2, prev, cand)
        arg = tot.argmin(0)
        cost = tot[arg, np.arange(len(cand))] + emission(S[t], cand)
        back.append(keep[arg])
        hist.append(cand)
    # backtrack
    i = int(np.argmin(cost))
    path = [hist[-1][i]]
    for t in range(n - 1, 0, -1):
        i = int(back[t - 1][i])
        path.append(hist[t - 1][i])
    path = np.array(path[::-1])

    # re-articulation: same pitch held across a quarter boundary but a fresh onset in Basic Pitch's onset map
    d = np.load("work/raw_post.npz"); onset = d["onset"]; otimes = d["times"]
    voices = []
    for v in range(4):
        seq = []
        for t in range(n):
            p = int(path[t, v])
            midi = None if p == REST else p + LO
            attack = midi is not None and (t == 0 or path[t-1, v] != p)
            if midi is not None and not attack and t % 2 == 0:
                m = (otimes >= edges[t] - 0.04) & (otimes <= edges[t] + 0.06)
                if m.any() and onset[m, midi - 21].max() > 0.35:
                    attack = True
            seq.append([midi, bool(attack)])
        voices.append(seq)
    json.dump({"per_tap": PER_TAP, "edges": edges.tolist(), "voices": voices,
               "names": ["Tenor 1", "Lead", "Baritone", "Bass"]}, open("work/voices.json", "w"))
    print("wrote work/voices.json:", n, "slots")

if __name__ == "__main__":
    main()
