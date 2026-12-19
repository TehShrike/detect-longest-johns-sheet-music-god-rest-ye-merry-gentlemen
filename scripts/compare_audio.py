"""Play the score against the recording, so wrong notes stand out by ear.

Reads the MIDI that LilyPond writes for the score, puts every note at its real time
in the recording (using the beat map), synthesizes it, and mixes it with the original.

usage: compare_audio.py score/god_rest_ye.midi out.wav [--voices 0,3] [--stem] [--split] [--from SEC] [--to SEC]
  --voices  which parts to synthesize (0 Tenor 1, 1 Lead, 2 Baritone, 3 Bass); default all
  --stem    play against the focus stems of those parts (audio/stem_*.wav) instead of the full recording,
            so a single singer can be checked almost on his own
  --split   original in the left ear, synthesized parts in the right
  --from/--to  only render part of the song
"""
import sys, glob, warnings, numpy as np, soundfile as sf, librosa
warnings.filterwarnings("ignore", module="pretty_midi")
import pretty_midi

args = sys.argv[1:]
midi_path, out = args[0], args[1]
opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
voices = [int(x) for x in opt("--voices", "0,1,2,3").split(",")]
split = "--split" in args
stem = "--stem" in args
t_from, t_to = float(opt("--from", 0)), float(opt("--to", 1e9))

SR = 44100
TUNING = 2 ** (-0.17 / 12)          # the recording sits ~17 cents flat of A440
START = 2                           # slot of the pickup; 4 slots per tap, a quarter = 2 slots
EARLY = 0.05                        # singers' consonants land slightly before the beat
beats = np.loadtxt("work/beats.txt")
edges = []
for a, b in zip(beats[:-1], beats[1:]):
    edges += [a + (b - a) * k / 4 for k in range(4)]
edges.append(beats[-1])
edges = np.array(edges)
slot_time = lambda s: float(np.interp(s, np.arange(len(edges)), edges))

if stem:
    files = [f for v in voices for f in glob.glob(f"audio/stem_{v}_*.wav")]
    if len(files) != len(voices):
        sys.exit("no focus stems in audio/ (run scripts/stems.py)")
    orig = sum(librosa.load(f, sr=SR)[0] for f in files)
else:
    orig, _ = librosa.load("audio/song_mono.wav", sr=SR)
synth = np.zeros((4, len(orig) + SR))

pm = pretty_midi.PrettyMIDI(midi_path)
tracks = [i for i in pm.instruments if i.notes]
for v, inst in enumerate(tracks[:4]):
    if v not in voices:
        continue
    for n in inst.notes:
        q0 = pm.time_to_tick(n.start) / pm.resolution
        q1 = pm.time_to_tick(n.end) / pm.resolution
        t0, t1 = slot_time(START + 2 * q0) - EARLY, slot_time(START + 2 * q1) - EARLY
        i0, i1 = max(0, int(t0 * SR)), int(t1 * SR)
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0) / SR
        f0 = librosa.midi_to_hz(n.pitch) * TUNING
        # A struck-key tone, not a sung one, so it stands apart from the singers: no vibrato, an instant
        # attack, upper partials that die away first, and a level that settles instead of fading out,
        # so a held note stays audible to its end and its cut-off can be heard.
        phase = 2 * np.pi * f0 * t
        tone = sum(np.sin(h * phase) * np.exp(-t * (0.3 + 0.6 * h)) / h ** 1.1 for h in range(1, 11))
        tone += sum(0.5 / 2 ** (h - 1) * np.sin(h * phase) for h in range(1, 5))
        env = np.minimum(1, t / 0.004) * np.minimum(1, (t[-1] - t + 1e-3) / 0.03)
        synth[v, i0:i1] += tone * env

synth = synth[:, :len(orig)]
mix = synth.sum(0)
mix /= np.abs(mix).max() + 1e-9
o = orig / (np.abs(orig).max() + 1e-9)
if split:
    stereo = np.stack([o * 0.8, mix * 0.6], 1)
else:
    stereo = np.stack([o * 0.6 + mix * 0.35] * 2, 1)
a, b = int(t_from * SR), min(int(t_to * SR), len(stereo))
sf.write(out, stereo[a:b], SR)
print(f"wrote {out} ({(b - a) / SR:.1f}s, voices {voices}, against {'their focus stems' if stem else 'the recording'}, "
      f"{'split L=original R=score' if split else 'mixed'})")
