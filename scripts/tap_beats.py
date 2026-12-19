"""Tap along to the song to record a beat map.

usage: .venv/bin/python scripts/tap_beats.py [audio.wav] [out.txt]

Press Enter to start playback, then tap SPACE on every beat (quarter note).
Press q to stop early. Writes one timestamp (seconds) per line.
"""
import sys, time, select, subprocess, termios, tty

audio = sys.argv[1] if len(sys.argv) > 1 else "audio/song_mono.wav"
out = sys.argv[2] if len(sys.argv) > 2 else "work/beats_tapped.txt"

print(__doc__)
input("Ready? Press Enter to start the music... ")
fd = sys.stdin.fileno()
old = termios.tcgetattr(fd)
tty.setcbreak(fd)
proc = subprocess.Popen(["afplay", audio])
t0 = time.monotonic()
taps = []
try:
    while proc.poll() is None:
        ready, _, _ = select.select([sys.stdin], [], [], 0.02)
        if not ready:
            continue
        ch = sys.stdin.read(1)
        t = time.monotonic() - t0
        if ch == " ":
            taps.append(t)
            print(f"\r  beat {len(taps):4d}   {t:7.2f}s   ", end="", flush=True)
        elif ch in ("q", "Q"):
            break
finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old)
    if proc.poll() is None:
        proc.terminate()

with open(out, "w") as f:
    f.writelines(f"{t:.3f}\n" for t in taps)
print(f"\n\nSaved {len(taps)} beats to {out}")
