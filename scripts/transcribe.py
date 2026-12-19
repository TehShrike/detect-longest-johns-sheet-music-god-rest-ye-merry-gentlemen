"""Turn the Basic Pitch salience + the beat map into four voice lines on an eighth-note grid.

Grid: the tapped beat is a half note (2/2 time); 4 slots per tap = eighth notes.
Parts: 0 Tenor 1, 1 Lead, 2 Baritone, 3 Bass.

Default (needs the focus stems from scripts/stems.py): each part is a SINGER, found by his stereo
position. Every singer is tracked on his own in his own stem, so a line keeps its singer when parts
cross, and a low singer's overtones are not mistaken for a higher part.

  --pitch-order   the earlier method on the mono mix: one joint beam search in which the parts are
                  simply the 1st..4th highest pitch. Singers that cross swap parts.

Both look for lines that
  * claim the strongest salience (a voice only sings where there is evidence),
  * stay inside the part's range and move smoothly,
  * prefer note changes on quarter-note boundaries.

usage: transcribe.py [--pitch-order] [--out work/voices.json]
       (reads work/raw_post.npz, work/stem_*_post.npz, work/beats.txt)
"""
import sys, json, itertools, numpy as np
sys.path.insert(0, "scripts")
from salience import load_post, slot_edges, slot_salience, stem_salience, have_stems, LO, HI

PER_TAP = 4
REST = -1
NAMES = ["Tenor 1", "Lead", "Baritone", "Bass"]
# (hard_lo, core_lo, core_hi, hard_hi) in MIDI.
# Pitch-order parts are bands of the texture, so the bands are narrow:
RANGES = np.array([
    (54, 58, 66, 70),   # Tenor 1   F#3..A#4, comfortable A#3..F#4
    (49, 51, 59, 64),   # Lead      C#3..E4,  comfortable D#3..B3
    (42, 46, 54, 58),   # Baritone  F#2..A#3, comfortable A#2..F#3
    (36, 39, 46, 50),   # Bass      C2..D3,   comfortable D#2..A#2
])
# A singer covers his whole voice, and the stem already says who is singing, so these are wide:
SINGER_RANGES = np.array([
    (50, 56, 66, 70),   # Tenor 1   D3..A#4,  comfortable G#3..F#4
    (46, 49, 63, 66),   # Lead      A#2..F#4, comfortable C#3..D#4
    (41, 44, 58, 62),   # Baritone  F2..D4,   comfortable G#2..A#3
    (36, 38, 48, 53),   # Bass      C2..F3,   comfortable D2..C3
])
# Where only some parts sing: (first tap, last tap, parts that sing). Everywhere else all four
# parts sing all the time, and a part with no pitch of its own doubles another part (unison).
SOLOS = [(41.5, 57.5, {1})]          # verse 2, lines 1-2: Lead alone
# Where all four sing ONE line together: (first tap, last tap). A unison has no stereo position of its own
# (it smears across all four stems), so the line is tracked once, on the full mix, and given to every part
# at the same octave. Move a part down an octave by hand if that is what he sings.
UNISON = [(161.5, 177.5)]            # verse 5, lines 1-2 (the tune shows in the Lead, Baritone and Bass stems,
                                     # there are no low bass notes, and the Tenor 1 stem is almost empty)
UNISON_RANGE = (46, 49, 63, 66)      # A#2..F#4, comfortable C#3..D#4 (the tune's range)
W = dict(
    claim=0.04,         # a pitch must have more salience than this to be worth giving its own part
    dup=0.0,            # (pitch-order) extra cost of a part doubling another part's pitch (unison)
    range=0.04,         # per semitone outside the comfortable range
    leap=0.012,         # per semitone of melodic motion
    big_leap=0.05,      # extra per semitone beyond a 5th
    change_on=0.01,     # changing note on a quarter-note boundary
    change_off=0.10,    # changing note on an off-beat eighth
    toggle=0.08,        # starting or stopping (rest <-> note)
    own=1.0,            # (singers) how strongly a note that is louder in another singer's stem is discounted
    mix=0.25,           # (singers) weight of the full mix: a singer with nothing in his own stem doubles a sounding note
)
# Key prior (E-flat minor): extra cost for a voice on a pitch class outside the key.
# Index = pitch class (0 = C). D natural is the leading tone, so only lightly penalised.
KEY_COST = np.array([0.05, 0, 0.015, 0, 0.06, 0, 0, 0.05, 0, 0.06, 0, 0])
# The first eighth of each quarter often holds the singer's slide into the note; trust it less.
FIRST_EIGHTH_WEIGHT = 0.6
BEAM = 800
MAX_PEAKS = 7


def singing(t):
    """Which parts must sing in slot t (the rest must rest)."""
    tap = 1 + t / PER_TAP
    for a, b, who in SOLOS:
        if a <= tap < b:
            return who
    return {0, 1, 2, 3}


# ------------------------------------------------------------------ singers (stems)

def singer_evidence(stems, mix):
    """(4, slots, pitches) evidence that singer v sings pitch p in slot t.

    A singer's own stem counts in full where he is the loudest of the four on that pitch, and less where
    another stem is louder (what reaches a stem from a neighbour is weaker than the neighbour's own copy).
    The full mix is added at low weight, so a singer hidden in a unison still lands on a sounding note."""
    lead = stems.max(0, keepdims=True) + 1e-6
    return stems * (stems / lead) ** W["own"] + W["mix"] * mix[None]


def in_unison(t):
    tap = 1 + t / PER_TAP
    return any(a <= tap < b for a, b in UNISON)


def track_line(E, rng, sings=lambda t: True):
    """Exact Viterbi for one line over (pitch | rest) per slot. E: (slots, pitches) evidence;
    rng: (hard_lo, core_lo, core_hi, hard_hi); sings(t): must the line sound in slot t (else it rests)."""
    n, P = E.shape
    lo, clo, chi, hi = rng
    m = np.arange(LO, HI + 1)
    static = W["range"] * (np.maximum(clo - m, 0) + np.maximum(m - chi, 0)) + KEY_COST[m % 12]
    static = np.where((m < lo) | (m > hi), 1e3, static)
    d = np.abs(m[:, None] - m[None, :])
    leap = W["leap"] * d + W["big_leap"] * np.maximum(d - 7, 0)

    def emit(t):
        e = np.empty(P + 1)                              # index P = rest
        if sings(t):
            e[:P] = -(E[t] - W["claim"]) + static; e[P] = 1e3
        else:
            e[:P] = 1e3; e[P] = 0.0
        return e

    cost = emit(0)
    back = np.zeros((n, P + 1), int)
    for t in range(1, n):
        change = W["change_off"] if t % 2 else W["change_on"]
        T = np.full((P + 1, P + 1), W["toggle"] + change)
        T[:P, :P] = leap + change
        np.fill_diagonal(T, 0.0)
        tot = cost[:, None] + T
        back[t] = tot.argmin(0)
        cost = tot.min(0) + emit(t)
    path = [int(cost.argmin())]
    for t in range(n - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    path = np.array(path[::-1])
    return np.where(path == P, REST, path)


def by_singer(edges):
    stems, mix = stem_salience(edges)
    E = singer_evidence(stems, mix)
    E[:, 0::2] *= FIRST_EIGHTH_WEIGHT                    # even slots = first eighth of a quarter note
    path = np.stack([track_line(E[v], SINGER_RANGES[v], lambda t, v=v: v in singing(t)) for v in range(4)], axis=1)
    if UNISON:
        M = mix.copy(); M[0::2] *= FIRST_EIGHTH_WEIGHT
        line = track_line(M, UNISON_RANGE)
        for t in range(len(path)):
            if in_unison(t):
                path[t, :] = line[t]
    onsets = [np.load(f"work/stem_{v}_post.npz") for v in range(4)]      # each singer's own onsets
    return path, onsets


# ------------------------------------------------------------------ pitch order (mono mix)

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

def by_pitch_order(edges):
    times, sal = load_post()
    S = slot_salience(times, sal, edges)
    n, P = S.shape
    S[0::2] *= FIRST_EIGHTH_WEIGHT          # even slots = first eighth of a quarter note
    pk = [set(peaks(S[t])) for t in range(n)]
    cands = [sorted(pk[t] | (pk[t-1] if t else set()) | (pk[t+1] if t < n-1 else set())) for t in range(n)]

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
    return np.array(path[::-1]), [np.load("work/raw_post.npz")] * 4


# ------------------------------------------------------------------

def main():
    args = sys.argv[1:]
    out = args[args.index("--out") + 1] if "--out" in args else "work/voices.json"
    beats = np.loadtxt("work/beats.txt")
    edges = slot_edges(beats, PER_TAP)
    if "--pitch-order" in args:
        method = "pitch order"
        path, onsets = by_pitch_order(edges)
    elif have_stems():
        method = "singers"
        path, onsets = by_singer(edges)
    else:
        sys.exit("no stems in work/ (run scripts/stems.py and detect_notes.py on each stem), or pass --pitch-order")
    n = len(path)

    # re-articulation: same pitch held across a quarter boundary but a fresh onset in Basic Pitch's onset map
    mono = np.load("work/raw_post.npz")
    unison = method == "singers" and UNISON
    voices = []
    for v in range(4):
        seq = []
        for t in range(n):
            p = int(path[t, v])
            midi = None if p == REST else p + LO
            attack = midi is not None and (t == 0 or path[t-1, v] != p)
            if midi is not None and not attack and t % 2 == 0:
                src = mono if unison and in_unison(t) else onsets[v]      # one rhythm for all parts in a unison
                # a sung onset sits just before the tapped beat; this window catches 24 of 25 repeated notes
                # of the known tune and re-strikes 12 of 33 held ones (wider or earlier windows do worse)
                m = (src["times"] >= edges[t] - 0.08) & (src["times"] <= edges[t] + 0.06)
                if m.any() and src["onset"][m, midi - 21].max() > 0.35:
                    attack = True
            seq.append([midi, bool(attack)])
        voices.append(seq)
    json.dump({"per_tap": PER_TAP, "edges": edges.tolist(), "voices": voices, "names": NAMES, "method": method},
              open(out, "w"))
    print(f"wrote {out}: {n} slots, parts by {method}")

if __name__ == "__main__":
    main()
