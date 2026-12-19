#!/bin/sh
# Full regeneration from the recording. Normally you only need ./render.sh after editing the .ly.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
SRC="God Rest ye Merry Gentlemen [IysS6qvk3tc].webm"
mkdir -p audio work score
[ -f audio/song_mono.wav ] || ffmpeg -loglevel error -i "$SRC" -vn -ac 1 -ar 44100 audio/song_mono.wav
[ -f work/raw_post.npz ] || $PY scripts/detect_notes.py audio/song_mono.wav work/raw          # Basic Pitch
# beat map from your taps (scripts/tap_beats.py); extra beats cover the held/final chords you didn't tap
$PY scripts/align_beats.py audio/song_mono.wav work/beats_tapped.txt work/beats.txt \
  --append 109.60,110.40,111.15,113.00,114.85
$PY scripts/transcribe.py                                   # 4 voices on an eighth-note grid
$PY scripts/write_ly.py score/god_rest_ye.ly "$@"           # refuses to overwrite your edits unless --force
./render.sh
