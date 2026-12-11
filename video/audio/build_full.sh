#!/bin/bash
# Mix every clip's voice and join them into renders/self-steering-curious.mp4 (run from video/, after exporting
# each clip). Recordings and offsets as agreed with Francisco on 2026-12-11:
#   01-why      audio/01-why-ss.m4a          24.85
#   02-setup    audio/02-setup-ss-take2.m4a  10.45  (re-recorded: the first take, 02-why-ss.m4a, had a 0.31 s
#               recording dropout in "steer" at 35.11 s)
#   03-results  audio/03-results-ss.m4a      38.2   (the full take; an earlier partial attempt is before it)
#   04-close    audio/04-close-ss.m4a        65.5   (the last of three attempts, which starts at 66.0 s: the speech at
#               61.0-63.8 s is a restart; found by matching its spectrogram against the other attempts). It is
#               3-4 dB quieter than clips 1-3, with 5 dB less at 700-2000 Hz, so it gets +7.5 dB around 1.2 kHz,
#               and half a semitone lower pitch (spoken about a semitone higher than clips 1-3; tempo kept)
# Recordings and exported videos are in s3://retreat-2026/value-self-steering/paper-video/ (audio/, renders/).
# Each clip is then levelled to -29.5 LUFS ("-25.5 was way too loud") with a peak limiter.
set -euo pipefail
audio/mix_voice.sh 01-why audio/01-why-ss.m4a 24.85 | sed -n 1p
audio/mix_voice.sh 02-setup audio/02-setup-ss-take2.m4a 10.45 | sed -n 1p
audio/mix_voice.sh 03-results audio/03-results-ss.m4a 38.2 | sed -n 1p
EXTRA_AF="equalizer=f=1200:t=o:w=1.6:g=7.5,asetrate=46656,aresample=48000,atempo=1.02881" FADE_AT=23.25 audio/mix_voice.sh 04-close audio/04-close-ss.m4a 65.5 | sed -n 1p
mkdir -p renders/leveled
: > renders/leveled/list.txt
for c in 01-why 02-setup 03-results 04-close; do
  I=$(ffmpeg -hide_banner -i renders/voiced/$c.mp4 -af ebur128 -f null - 2>&1 | grep -E "^\s+I:" | awk '{print $2}')
  g=$(python3 -c "print(round(-29.5 - ($I), 2))")
  ffmpeg -v error -y -i renders/voiced/$c.mp4 -c:v copy -af "volume=${g}dB,alimiter=limit=0.89:level=false" \
    -c:a aac -b:a 256k renders/leveled/$c.mp4
  echo "file '$PWD/renders/leveled/$c.mp4'" >> renders/leveled/list.txt
  echo "$c: $I LUFS, gain $g dB"
done
# write to a new file and move it into place, so a player that has the old one open is not fed a half-written file
ffmpeg -v error -y -f concat -safe 0 -i renders/leveled/list.txt -c copy renders/self-steering-curious.tmp.mp4
mv renders/self-steering-curious.tmp.mp4 renders/self-steering-curious.mp4
echo "wrote renders/self-steering-curious.mp4 ($(ffprobe -v error -show_entries format=duration -of csv=p=0 renders/self-steering-curious.mp4) s)"
