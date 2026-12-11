"""Turn down short windows of a WAV file with smooth fades, so that clicks go without audible cuts.

Usage: python3 duck_clicks.py <in.wav> <out.wav> < windows.txt     (one "start end" pair in seconds per line)
Each window is brought down by 30 dB, with an 8 ms raised-cosine fade on each side. Written 2026-12-11 to replace
ffmpeg's volume=0 switching, which made hard dropouts that Francisco heard as "little cuts to my voice".
"""
import sys
import wave

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
with wave.open(src) as w:
    params = w.getparams()
    assert params.nchannels == 1 and params.sampwidth == 2, "expects mono 16-bit audio"
    x = np.frombuffer(w.readframes(params.nframes), np.int16).astype(float)
sr = params.framerate
gain = np.ones(len(x))
floor, ramp = 10 ** (-30 / 20), int(0.008 * sr)
fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp))  # 0 -> 1
for line in sys.stdin:
    if not line.strip():
        continue
    a, z = (int(float(v) * sr) for v in line.split())
    g = np.full(z - a + 2 * ramp, floor)
    g[:ramp] = 1 - (1 - floor) * fade
    g[-ramp:] = floor + (1 - floor) * fade
    lo, hi = a - ramp, z + ramp
    seg = g[max(0, -lo):len(g) - max(0, hi - len(x))]
    lo, hi = max(lo, 0), min(hi, len(x))
    gain[lo:hi] = np.minimum(gain[lo:hi], seg)
with wave.open(dst, "wb") as w:
    w.setparams(params)
    w.writeframes(np.clip(x * gain, -32768, 32767).astype(np.int16).tobytes())
