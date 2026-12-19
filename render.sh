#!/bin/sh
# Edit -> render -> listen loop.
#   ./render.sh                 PDF + MIDI + score/compare.wav (all parts mixed with the recording)
#   ./render.sh 3               same, but only the Bass is played against the recording (0 T1, 1 Lead, 2 Bari, 3 Bass)
#   ./render.sh 1 40 60         only the Lead, only 0:40-1:00
#   ./render.sh 1 40 60 stem    the Lead against his own focus stem (the other singers turned down)
set -e
cd "$(dirname "$0")"
(cd score && lilypond -s god_rest_ye.ly)
.venv/bin/python scripts/compare_audio.py score/god_rest_ye.midi score/compare.wav \
  --voices "${1:-0,1,2,3}" --from "${2:-0}" --to "${3:-999}" ${4:+--stem}
echo "Open score/god_rest_ye.pdf and play score/compare.wav"
