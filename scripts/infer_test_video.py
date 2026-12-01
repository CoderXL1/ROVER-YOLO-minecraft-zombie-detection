"""Render detections for a held-out compressed recording with FFmpeg."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from detection_eval import draw_box, load_names


def video_dimensions(source, max_width):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                   "-show_entries", "stream=width,height", "-of", "json", str(source)])
    stream = json.loads(raw)["streams"][0]
    scale = min(1, max_width/stream["width"])
    return tuple(max(2, round(stream[k]*scale/2)*2) for k in ("width", "height"))


def check_held_out(source, dataset):
    video_id = source.stem.split("_")[0]
    def groups(split):
        return {p.stem.split("_")[0] for p in (dataset / "images" / split).iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    if video_id not in groups("test") or video_id in groups("train") | groups("val"):
        raise ValueError(f"{source.name} must use the source ID of a held-out test recording")


def render(source, destination, model, predict, names, confidence, nms, fps=15, width=1280):
    if fps <= 0 or width < 2:
        raise ValueError("FPS must be positive and width must be >= 2")
    if destination.resolve() == source.resolve():
        raise ValueError("Input and output must be separate files")
    w, h = video_dimensions(source, width)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(prefix="render-", suffix=".mp4", dir=destination.parent, delete=False)
    temp.close()
    decode = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(source), "-map", "0:v:0",
              "-vf", f"fps={fps},scale={w}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    encode = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
              "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
              "-threads", "3", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart", temp.name]
    frame_size = w*h*3
    count = 0
    try:
        with subprocess.Popen(decode, stdout=subprocess.PIPE) as reader:
            try:
                with subprocess.Popen(encode, stdin=subprocess.PIPE) as writer:
                    try:
                        while True:
                            raw = reader.stdout.read(frame_size)
                            if not raw:
                                break
                            if len(raw) != frame_size:
                                raise RuntimeError("Decoded a truncated frame")
                            frame = np.frombuffer(raw, dtype=np.uint8).reshape(h,w,3).copy()
                            for c, s, x1, y1, x2, y2 in predict(model, frame, conf=confidence, iou=nms):
                                if s >= confidence:
                                    draw_box(frame, int(c), (x1, y1, x2, y2), f"{names[int(c)]} {s:.2f}")
                            writer.stdin.write(frame)
                            count += 1
                    finally:
                        writer.stdin.close()
                    if writer.wait():
                        raise RuntimeError("FFmpeg video encoding failed")
            finally:
                reader.stdout.close()
            if reader.wait() or not count:
                raise RuntimeError("FFmpeg decoding failed or the input had no video frames")
        os.replace(temp.name, destination)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--width", type=int, default=1280)
    args = parser.parse_args()
    check_held_out(args.source, args.data)
    report = json.loads(args.metrics.read_text())
    from detector import load_detector
    model, predict_bgr = load_detector(args.weights)
    count = render(args.source, args.out, model, predict_bgr,
                   load_names(args.data), report["confidence"], report["nms_iou"], args.fps, args.width)
    print(f"{count} frames, {count/args.fps:.2f}s")
