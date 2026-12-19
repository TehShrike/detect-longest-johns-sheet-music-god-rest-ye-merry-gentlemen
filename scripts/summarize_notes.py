import sys, csv, collections, librosa
rows = list(csv.DictReader(open(sys.argv[1])))
hist = collections.Counter(int(r["midi"]) for r in rows)
print("pitch histogram (count):")
for m in range(min(hist), max(hist) + 1):
    print(f"  {librosa.midi_to_note(m):>4} {'#' * hist.get(m, 0)}")
print("\nnotes per 4-second window:")
dens = collections.Counter(int(float(r["start"]) // 4) for r in rows)
for k in range(0, 30):
    print(f"  {k*4:3d}s {'#' * dens.get(k, 0)}")
