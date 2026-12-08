"""Render camera paths through every dream-ssl corpus scene, for fine-tuning the proxy (phase 2).

The corpus is dream-ssl's make-corpus output (`<room>__local-assets/<seed>/scene__local-assets.blend`),
the same scenes the benchmark scores against Places365. Each scene gets two in-place rotations and
one walk (blender_paths.py), rendered in Cycles at the proxy's size. Every room type keeps one
scene back for validation (the lowest seed), so the fine-tune's fit can be checked on unseen
synthetic scenes.

Several Blender processes run at once: per frame, the time goes to the CPU (scene sync, saving),
not the GPU. A scene with done.json is skipped, so the job can be stopped and resumed.

uv run python src/proxy-model/render_corpus.py [--workers 4] [--limit N] [--shard i/n]
(Slurm: render_corpus.sbatch, an array of such workers.)
Out: OUT/<room>/<seed>/{frames/, cameras.json, done.json}, OUT/scenes.jsonl, OUT/render.log
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
CORPUS = Path("/mnt/home/nathan.reilly/projects/dream-ssl/output/scene-corpus")
BLENDER = Path("/mnt/home/nathan.reilly/vendor/blender/blender-5.2.2-linux-x64/blender")
OUT = Path("/mnt/data/nathan.reilly/proxy-model/synth_dreamssl/renders")
SUFFIX = "__local-assets"
STALE_S = 2 * 3600            # a claim this old without done.json is a dead worker's: take it over


def scenes() -> list[dict]:
    """Every corpus scene with a .blend, one validation scene per room (its lowest seed)."""
    rows = []
    for room_dir in sorted(CORPUS.glob(f"*{SUFFIX}")):
        room = room_dir.name[: -len(SUFFIX)]
        seeds = sorted(d.name for d in room_dir.iterdir() if d.is_dir() and (d / f"scene{SUFFIX}.blend").exists())
        for i, s in enumerate(seeds):
            rows.append({"id": f"{room}/{s}", "room": room, "seed": s, "split": "val" if i == 0 else "train",
                         "blend": str(room_dir / s / f"scene{SUFFIX}.blend")})
    return rows


def claim(out: Path) -> bool:
    """Atomically claim a scene, so several workers (local or Slurm) never render the same one."""
    out.mkdir(parents=True, exist_ok=True)
    c = out / "claim"
    if c.exists() and time.time() - c.stat().st_mtime > STALE_S:
        c.unlink(missing_ok=True)
    try:
        fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.environ.get('SLURM_JOB_ID', 'local')} {os.getpid()}\n".encode())
    os.close(fd)
    return True


def render(row: dict, samples: int, log) -> dict:
    out = OUT / row["id"]
    if (out / "done.json").exists():
        return {**row, **json.loads((out / "done.json").read_text()), "skipped": True}
    if not claim(out):
        return {**row, "skipped": True, "claimed": True}
    seed = zlib.crc32(row["id"].encode())
    t0 = time.time()
    with open(out / "blender.log", "w") as f:
        p = subprocess.run([str(BLENDER), "-b", row["blend"], "--python", str(HERE / "blender_paths.py"), "--",
                            "--out", str(out), "--seed", str(seed), "--samples", str(samples)],
                           stdout=f, stderr=subprocess.STDOUT, timeout=4 * 3600)
    ok = (out / "done.json").exists()
    res = {**row, "ok": ok, "returncode": p.returncode, "wall_s": round(time.time() - t0, 1)}
    if ok:
        res.update(json.loads((out / "done.json").read_text()))
    log(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: this worker starts at the i-th of n evenly spaced offsets")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = scenes()
    if not (OUT / "scenes.jsonl").exists():
        (OUT / "scenes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if a.limit:
        rows = rows[: a.limit]
    i, n = map(int, a.shard.split("/"))
    k = len(rows) * i // n
    rows = rows[k:] + rows[:k]                     # workers start apart, then take whatever is unclaimed
    logf = open(OUT / "render.log", "a", buffering=1)
    t0 = time.time()
    done = [0]

    def log(r):
        (OUT / r["id"] / "claim").unlink(missing_ok=True) if not r.get("ok") else None
        done[0] += 1
        logf.write(json.dumps({**r, "t": round(time.time() - t0)}) + "\n")
        print(f"[{done[0]}/{len(rows)}] {r['id']}: ok={r['ok']} {r.get('frames', 0)} frames in {r['wall_s']} s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda r: render(r, a.samples, log), rows))
    print(f"all done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
