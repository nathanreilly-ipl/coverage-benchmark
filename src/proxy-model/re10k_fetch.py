"""RealEstate10K: choose clips and print the commands that fetch their frames.

The official release (/mnt/data/datasets/RealEstate10K, from realestate10k-public-files) has
camera files only. Each is a YouTube URL, then one line per frame: timestamp (microseconds),
fx fy cx cy (normalised by width and height), two zeros, and a 3x4 world-to-camera matrix. The
frames themselves have to be downloaded from YouTube, and a share of the videos are no longer
available.

This script chooses clips from the camera files alone:
- the test split, one clip per video;
- at least 60 frames;
- ranked by how far the camera turns (the yaw range), since episodes need views of the same scene
  from other directions.

It writes selection/re10k_clips.csv and prints, per clip:
- a yt-dlp command that downloads only that clip's time range, at most 720p;
- a frame-extraction command (`re10k_fetch.py extract`) that writes the frames at the camera
  file's timestamps.

Nothing is downloaded unless the printed commands are run.

uv run python src/proxy-model/re10k_fetch.py select [--n 200]
uv run python src/proxy-model/re10k_fetch.py commands > fetch.sh   # review, then: bash fetch.sh
"""

from __future__ import annotations

import argparse
import csv
import shlex
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CAMS = Path("/mnt/data/datasets/RealEstate10K/RealEstate10K")
OUT = Path("/mnt/data/nathan.reilly/datasets/re10k")
MIN_FRAMES = 60


def read_clip(path: Path):
    lines = path.read_text().split("\n")
    url = lines[0].strip()
    rows = np.array([[float(x) for x in l.split()] for l in lines[1:] if l.strip()])
    ts = rows[:, 0].astype(np.int64)
    intr = rows[:, 1:5]
    w2c = rows[:, 7:19].reshape(-1, 3, 4)
    return url, ts, intr, w2c


def yaw_range(w2c: np.ndarray) -> float:
    """Range of the camera's forward direction around the vertical (mean -y of the cameras), degrees."""
    R = w2c[:, :3, :3]
    fwd = R[:, 2, :]                 # camera z axis in world (rows of w2c are camera axes)
    up = -R[:, 1, :].mean(0)
    up /= np.linalg.norm(up)
    e1 = fwd[0] - (fwd[0] @ up) * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    ang = np.unwrap(np.arctan2(fwd @ e2, fwd @ e1))
    return float(np.degrees(ang.max() - ang.min()))


def select(n: int):
    rows = []
    for p in sorted((CAMS / "test").glob("*.txt")):
        url, ts, intr, w2c = read_clip(p)
        if len(ts) < MIN_FRAMES:
            continue
        rows.append({"clip": p.stem, "url": url, "video": url.split("v=")[-1], "frames": len(ts),
                     "start_s": ts[0] / 1e6, "end_s": ts[-1] / 1e6, "yaw_range_deg": round(yaw_range(w2c), 1)})
    best = {}
    for r in rows:                   # one clip per video: the one that turns most
        if r["video"] not in best or r["yaw_range_deg"] > best[r["video"]]["yaw_range_deg"]:
            best[r["video"]] = r
    chosen = sorted(best.values(), key=lambda r: -r["yaw_range_deg"])[:n]
    with open(HERE / "selection" / "re10k_clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chosen[0]))
        w.writeheader()
        w.writerows(chosen)
    yr = np.array([r["yaw_range_deg"] for r in chosen])
    print(f"{len(rows)} test clips with >= {MIN_FRAMES} frames from {len(best)} videos; chose {len(chosen)}; "
          f"yaw range median {np.median(yr):.0f} deg (min {yr.min():.0f})")


def commands():
    print("# RealEstate10K: download each chosen clip's time range, then extract its frames.")
    print(f"# Clips: {HERE / 'selection' / 're10k_clips.csv'}; output: {OUT}")
    print(f"mkdir -p {OUT}/videos {OUT}/frames")
    print("# yt-dlp needs ffmpeg to cut time ranges; the system has none, so use imageio-ffmpeg's binary")
    print("FF=$(uv run --with imageio-ffmpeg python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')")
    for r in csv.DictReader(open(HERE / "selection" / "re10k_clips.csv")):
        v = OUT / "videos" / f"{r['clip']}.mp4"
        sec = f"*{float(r['start_s']) - 1:.2f}-{float(r['end_s']) + 1:.2f}"
        print(f"[ -e {v} ] || uv run --with yt-dlp yt-dlp -q -f 'bv*[height<=720][ext=mp4]/bv*[height<=720]' "
              f"--download-sections {shlex.quote(sec)} --force-keyframes-at-cuts --ffmpeg-location \"$FF\" -o {v} {shlex.quote(r['url'])} "
              f"|| echo 'unavailable {r['clip']}'")
        print(f"[ -e {v} ] && uv run --with av python {HERE / 're10k_fetch.py'} extract {r['clip']}")


def extract(clip: str):
    """Frames of a downloaded clip at the camera file's timestamps: the decoded frame nearest each
    timestamp. The download starts 1 s before the clip, so times are relative to start - 1 s."""
    import av
    from PIL import Image
    url, ts, _, _ = read_clip(CAMS / "test" / f"{clip}.txt")
    out = OUT / "frames" / clip
    out.mkdir(parents=True, exist_ok=True)
    t0 = ts[0] / 1e6 - 1
    want = ts / 1e6 - t0
    with av.open(str(OUT / "videos" / f"{clip}.mp4")) as c:
        frames, times = [], []
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
            times.append(float(f.time))
    times = np.array(times) - times[0]
    for k, t in enumerate(want):
        i = int(np.argmin(np.abs(times - t)))
        Image.fromarray(frames[i]).save(out / f"{ts[k]}.jpg", quality=92)
    print(f"{clip}: {len(want)} frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "commands", "extract"])
    ap.add_argument("clip", nargs="?")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    {"select": lambda: select(a.n), "commands": commands, "extract": lambda: extract(a.clip)}[a.cmd]()
