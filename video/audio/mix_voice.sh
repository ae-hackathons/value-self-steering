#!/bin/bash
# Lay a Voice Memos recording over an exported Matinee clip.
#
# Usage: audio/mix_voice.sh <clip> <recording.m4a> <offset_s>    (run from writeup/video)
#   e.g. audio/mix_voice.sh 01-why audio/01-why.m4a 16.12
#
# <offset_s> is the time in the recording at which the clip's Record take started. Find it from the
# Space-bar clicks: they fall near offset + (end time of each beat in the take), give or take 0.5 s, so list
# the short bursts in the recording's pauses (audio/find_clicks.py) and choose the offset that fits them best.
# Offsets used: (fill in per recording).
#
# What it does (agreed with Francisco on 2026-12-10/11, after comparing versions):
#   - trims the recording to the clip, starting at <offset_s>, as long as the clip's beats add up to;
#   - removes the background hiss with ffmpeg's afftdn, which learns the hiss from the quietest 3 s before the take
#     (DENOISE=rnn uses RNNoise instead, model audio/models/sh.rnnn from GregorR/rnnoise-models). RNNoise was quieter
#     but cut soft consonants (the "s" and "c" of "insecure"); Francisco chose afftdn on 2026-12-11, comparing both;
#   - raises the level by 6 dB only (about -25 LUFS); -18 LUFS with compression was "way too loud";
#   - turns down each click that audio/find_clicks.py finds in a pause, in the raw recording and again in the
#     denoised audio (which shows faint clicks the hiss hid), by 30 dB with 8 ms fades (audio/duck_clicks.py),
#     but only near beat changes, where Space was pressed;
#     Earlier versions also muted a fixed window at every beat boundary and switched to silence abruptly;
#     that clipped his voice ("little cuts") and was dropped;
#   - with EXTRA_AF=<ffmpeg filters>, applies them after the denoiser (e.g. an EQ to match one recording to the others);
#   - with FADE_AT=<s>, fades the voice out from that time (after the last word) so a final hold is silent;
#   - writes renders/voiced/<clip>.mp4 from the clip's export renders/<clip>.mp4 (export it first).
set -euo pipefail
clip=$1; rec=$2; off=$3
bounds=$(python3 - "$clip/index.html" <<'PY'
import re, sys
durs = [float(d) for d in re.findall(r'id:\s*"[^"]+",\s*duration:\s*([0-9.]+)', open(sys.argv[1]).read())]
t = 0; out = []
for d in durs:
    t += d; out.append(round(t, 2))
print(" ".join(map(str, out)))
PY
)
total=${bounds##* }
tmp=$(mktemp -d -t voice)
# keep only clicks near a beat change (0.9 s before to 0.6 s after, or the clip's start), where Space was pressed;
# a click in mid-beat is a word ending or mouth sound, e.g. the released "d" of "gamed." in 02-setup
near_beats() {
  python3 -c '
import sys
b = [0.0] + [float(v) for v in sys.argv[1].split()]
for line in sys.stdin:
    a, z = map(float, line.split())
    if any(t - 0.9 <= a <= t + 0.6 for t in b):
        print(line.strip())
' "$bounds"
}
python3 audio/find_clicks.py "$rec" "$off" "$total" | near_beats > "$tmp/clicks1.txt"
if [ "${DENOISE:-fft}" = fft ]; then
  # spectral denoiser that learns the hiss from the quietest 3 s before the take starts: gentler on soft consonants
  # than RNNoise, which took the "s" and "c" out of "insecure" in 01-why
  quiet=$(ffmpeg -v error -i "$rec" -t "$off" -ac 1 -ar 16000 -f s16le - | python3 -c '
import sys, numpy as np
x = np.frombuffer(sys.stdin.buffer.read(), np.int16).astype(float); h = 1600
fr = np.array([(x[k:k + h] ** 2).mean() for k in range(0, len(x) - h, h)])
w = 30
best = min(range(len(fr) - w), key=lambda i: fr[i:i + w].max())
print(best * 0.1)')
  ffmpeg -v error -y -i "$rec" -af "highpass=f=60,aresample=48000,asendcmd=c='$quiet afftdn sn start; $(python3 -c "print($quiet+3)") afftdn sn stop',afftdn=nr=18:nf=-60,volume=6dB${EXTRA_AF:+,$EXTRA_AF}" \
    -ac 1 -c:a pcm_s16le "$tmp/full.wav"
  ffmpeg -v error -y -ss "$off" -i "$tmp/full.wav" -t "$total" -c:a pcm_s16le "$tmp/dn.wav"
else
  ffmpeg -v error -y -ss "$off" -i "$rec" -t "$total" \
    -af "highpass=f=60,aresample=48000,arnndn=m=audio/models/sh.rnnn:mix=${RNN_MIX:-1},volume=6dB" -ac 1 -c:a pcm_s16le "$tmp/dn.wav"
fi
python3 audio/duck_clicks.py "$tmp/dn.wav" "$tmp/a.wav" < "$tmp/clicks1.txt"
python3 audio/find_clicks.py "$tmp/a.wav" 0 "$total" | near_beats > "$tmp/clicks2.txt"
python3 audio/duck_clicks.py "$tmp/a.wav" "$tmp/b.wav" < "$tmp/clicks2.txt"
if [ -n "${FADE_AT:-}" ]; then
  # silence after the last word (FADE_AT, seconds into the clip), for a final beat that holds on screen
  ffmpeg -v error -y -i "$tmp/b.wav" -af "afade=t=out:st=$FADE_AT:d=0.3" -c:a pcm_s16le "$tmp/c.wav" && mv "$tmp/c.wav" "$tmp/b.wav"
fi
mkdir -p renders/voiced
ffmpeg -v error -y -i "renders/$clip.mp4" -i "$tmp/b.wav" -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -shortest \
  "renders/voiced/$clip.mp4"
n1=$(wc -l < "$tmp/clicks1.txt" | tr -d ' '); n2=$(wc -l < "$tmp/clicks2.txt" | tr -d ' ')
echo "wrote renders/voiced/$clip.mp4 (beats end at: $bounds; clicks turned down: $n1 + $n2)"
cat "$tmp/clicks1.txt" "$tmp/clicks2.txt" | sort -n | tr '\n' ';'; echo
rm -rf "$tmp"
