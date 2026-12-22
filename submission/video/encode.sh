#!/bin/sh
# FFMPEG=... sh encode.sh frames_dir out.mp4
"$FFMPEG" -y -loglevel error -f concat -safe 0 -i "$1/list.txt" -vf fps=20,format=yuv420p -c:v libx264 -preset veryfast -crf 20 -movflags +faststart "$2"
