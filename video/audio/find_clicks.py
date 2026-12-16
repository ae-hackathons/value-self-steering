"""Find key clicks (and other short clicks) in the pauses of a voice recording.

Usage: python3 find_clicks.py <recording> <offset_s> <length_s>
Prints one "start end" pair per click, in seconds from <offset_s>, padded so that muting them covers the click
(0.1 s before: in the mixed output the clicks landed about 50 ms earlier than measured here).

A click is a burst of high-frequency energy (above 4 kHz) that rises at least 12 dB within 10 ms, stands at least
18 dB above the background, is gone within 40 ms, and has only background (within 12 dB of it, ignoring other brief clicks: the 75th percentile of 5 ms frames)
in the 200 ms before it and 20-250 ms after it.
The last condition keeps consonants at word starts and ends (plosives look like clicks but touch speech).
It was 20 dB over 100/150 ms until 2026-12-11, which muted the quiet end of "gamed" in 02-setup.
Written 2026-12-11: muting fixed windows around each beat change missed most Space-bar clicks, which fell 0.2-0.5 s
from the change, often as two key-down/key-up pairs.
"""
import subprocess
import sys

import numpy as np
from scipy.signal import butter, sosfilt

path, offset, length = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
sr = 44100
pcm = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(offset), "-i", path, "-t", str(length), "-ac", "1",
                      "-ar", str(sr), "-f", "s16le", "-"], capture_output=True, check=True).stdout
x = np.frombuffer(pcm, np.int16).astype(float) / 32768
high = sosfilt(butter(4, 4000, "hp", fs=sr, output="sos"), x)
hop = int(0.005 * sr)  # 5 ms frames
n = len(x) // hop


def frame_db(signal):
    return 10 * np.log10((signal[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)


e, full = frame_db(high), frame_db(x)
e_floor, full_floor = np.percentile(e, 20), np.percentile(full, 20)
SILENT = 12  # dB above the background: quieter than the softest word endings
for i in range(4, n - 40):
    if not (e[i] - e[i - 2] >= 12 and e[i] - e_floor >= 18 and e[i] >= e[i - 1] and e[i] >= e[i + 1]):
        continue
    dur = int(np.sum(e[i:i + 16] > e[i] - 10))
    if dur > 8:
        continue
    before = np.percentile(full[max(0, i - 40):i - 1], 75) - full_floor
    after = np.percentile(full[i + dur + 4:i + dur + 50], 75) - full_floor
    # and no sustained speech (30 ms or more at 20 dB over the background) within 150 ms on either side:
    # a word's final consonant is released after a short silent closure, e.g. the "d" of "gamed."
    near_before = np.sum(full[max(0, i - 30):i - 1] - full_floor > 20)
    near_after = np.sum(full[i + dur + 1:i + dur + 30] - full_floor > 20)
    if before < SILENT and after < SILENT and near_before < 6 and near_after < 6:
        print(f"{max(0, i * 0.005 - 0.1):.3f} {(i + dur) * 0.005 + 0.06:.3f}")
