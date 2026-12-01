"""Sample 30 fps compressed recordings at 2, 6, 10, ... seconds."""
import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def extract(video, destination):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,nb_frames", "-of", "json", video,
    ])
    stream = json.loads(result)["streams"][0]
    if Fraction(stream["avg_frame_rate"]) != 30:
        raise ValueError(f"{video.name} requires the 30 fps compressed copy")
    video_id = video.stem.split("_")[0]
    for frame in range(60, int(stream["nb_frames"]), 120):
        target = destination / f"{video_id}_{frame:06d}.jpg"
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-ss", str(frame // 30),
            "-i", video, "-frames:v", "1", "-q:v", "2", "-y", target,
        ], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for recording in args.videos:
        extract(recording, args.destination)
