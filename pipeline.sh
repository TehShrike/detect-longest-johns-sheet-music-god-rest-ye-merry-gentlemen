#!/bin/sh
# Full regeneration from the recording. Normally you only need ./render.sh after editing the .ly.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
SRC="God Rest ye Merry Gentlemen [IysS6qvk3tc].webm"
CENTS=-17                                                     # the recording's tuning relative to A440
mkdir -p audio work score
[ -f audio/song_mono.wav ] || ffmpeg -loglevel error -i "$SRC" -vn -ac 1 -ar 44100 audio/song_mono.wav
[ -f audio/song_stereo.wav ] || ffmpeg -loglevel error -i "$SRC" -vn -ac 2 -ar 44100 audio/song_stereo.wav
[ -f work/raw_post.npz ] || $PY scripts/detect_notes.py audio/song_mono.wav work/raw --cents $CENTS   # Basic Pitch, full mix
# one "focus" stem per singer, by stereo position, and Basic Pitch on each (this is what tells the singers apart)
[ -f audio/stem_3_bass.wav ] || $PY scripts/stems.py
for f in audio/stem_?_*.wav; do
  k=$(basename "$f" | cut -c6)
  [ -f work/stem_${k}_post.npz ] || $PY scripts/detect_notes.py "$f" work/stem_$k --cents $CENTS
done
# beat map from your taps (scripts/tap_beats.py); extra beats cover the held/final chords you didn't tap
$PY scripts/align_beats.py audio/song_mono.wav work/beats_tapped.txt work/beats.txt \
  --append 109.60,110.40,111.15,113.00,114.85
$PY scripts/transcribe.py                                   # 4 singers on an eighth-note grid
$PY scripts/tune_match.py                                   # check: how much of the known tune each part carries
$PY scripts/write_ly.py score/god_rest_ye.ly "$@"           # refuses to overwrite your edits unless --force
./render.sh
