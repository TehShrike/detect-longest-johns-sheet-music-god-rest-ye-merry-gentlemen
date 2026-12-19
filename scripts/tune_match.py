"""How much of the known tune does each part carry, verse by verse?

The carol's melody is known, so it works as a ruler for a transcription that has no ground truth:
  * which part sings the tune in each verse, and how much of it was caught (exact pitch, per quarter note),
  * whether the pitch data is in step with the beat grid (the best shift should be 0 in every verse).

usage: tune_match.py [voices.json ...]        (default work/voices.json)
"""
import sys, json, numpy as np

# The tune in E-flat minor (E-flat3 = 51) as (midi, quarter notes), one list per bar; the pickup comes first.
Eb, F, Gb, Ab, Bb, Cb, Db, Eb4, Dl = 51, 53, 54, 56, 58, 59, 61, 63, 49
TUNE = [[(Eb, 1)],
        [(Eb, 1), (Bb, 1), (Bb, 1), (Ab, 1)], [(Gb, 1), (F, 1), (Eb, 1), (Dl, 1)], [(Eb, 1), (F, 1), (Gb, 1), (Ab, 1)], [(Bb, 3), (Eb, 1)],
        [(Eb, 1), (Bb, 1), (Bb, 1), (Ab, 1)], [(Gb, 1), (F, 1), (Eb, 1), (Dl, 1)], [(Eb, 1), (F, 1), (Gb, 1), (Ab, 1)], [(Bb, 3), (Bb, 1)],
        [(Cb, 1), (Ab, 1), (Bb, 1), (Cb, 1)], [(Db, 1), (Eb4, 1), (Bb, 1), (Ab, 1)], [(Gb, 1), (Eb, 1), (F, 1), (Gb, 1)], [(Ab, 2), (Gb, 1), (Ab, 1)],
        [(Bb, 2), (Cb, 1), (Bb, 1)], [(Bb, 1), (Ab, 1), (Gb, 1), (F, 1)], [(Eb, 2), (Gb, .5), (F, .5), (Eb, 1)], [(Ab, 2), (Gb, 1), (Ab, 1)],
        [(Bb, 1), (Cb, 1), (Db, 1), (Eb4, 1)], [(Bb, 1), (Ab, 1), (Gb, 1), (F, 1)], [(Eb, 3)]]
START, VERSE = 2, 160                  # slot of the first pickup; slots per verse + chorus


def template():
    t = []
    for bar in TUNE:
        for m, q in bar:
            t += [m] * int(q * 2)      # eighth-note slots
    return np.array(t)


def report(path):
    J = json.load(open(path))
    V = np.array([[x[0] if x[0] is not None else -1 for x in seq] for seq in J["voices"]])
    n = V.shape[1]
    tmpl = template()
    settled = np.arange(1, len(tmpl), 2)                 # the second eighth of every quarter (after the slide)

    def score(v, k, shift=0):
        idx = START + VERSE * k + shift + settled
        ok = (idx >= 0) & (idx < n)
        return (V[v][idx[ok]] == tmpl[settled][ok]).mean()

    print(f"{path}  (parts by {J.get('method', 'pitch order')})")
    print("  share of the tune's quarter notes at the right pitch, verse 1..5:")
    for v, name in enumerate(J["names"]):
        print(f"    {name:>9}: " + "  ".join(f"{100 * score(v, k):3.0f}%" for k in range(5)))
    best = int(np.argmax([np.mean([score(v, k) for k in range(5)]) for v in range(4)]))
    shifts = range(-4, 5)
    print(f"  best shift of the {J['names'][best]} against the tune, in eighth notes (0 = in step with the beat grid):")
    print("    " + "  ".join(f"v{k + 1}: {max(shifts, key=lambda s: score(best, k, s)):+d}" for k in range(5)))


if __name__ == "__main__":
    for p in sys.argv[1:] or ["work/voices.json"]:
        report(p)
