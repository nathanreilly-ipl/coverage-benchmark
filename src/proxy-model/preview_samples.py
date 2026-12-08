"""Phase 1 preview: what the proxy actually predicts, on a few reference episodes.

For each chosen episode:
1. Orbit video: the proxy generates a video from the input image along a smooth camera path through
   the targets on one side of the orbit (rotation: slerp; position: lerp; 8 frames per segment).
   The frames at the targets' poses are set next to the real targets.
2. As scored: for a near, a middle and a far target, the proxy generates the 5-frame clip it is
   scored on (input, then the target pose held). The generated target is shown next to the real one
   and its mask, with the target's zero-shot loss.

Writes OUT/preview/ (images, GIFs, index.html).

src/proxy-model/.venv/bin/python src/proxy-model/preview_samples.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import episodes as E  # noqa: E402
import proxy_wan as P  # noqa: E402
from score_zero_shot import LEVELS, noise_for  # noqa: E402

OUT = Path("/mnt/data/nathan.reilly/proxy-model/phase1/preview")
HIDDEN = np.array([227, 73, 72])


def choose(idx):
    """A ScanNet++ orbit and a DL3DV orbit, each with a wide span and many targets on one side."""
    picks = []
    for src in ("scannetpp", "dl3dv"):
        best = max((e for e in idx if e["source"] == src and e["kind"] == "orbit"),
                   key=lambda e: max(sum(a > 5 for a in e["azimuths"]), sum(a < -5 for a in e["azimuths"])) * 100 + e["azimuth_span_deg"])
        picks.append(best)
    return picks


def path_through(keys: list[np.ndarray], per_seg: int = 8) -> np.ndarray:
    """Camera-to-world poses along keyframes: slerp rotation, lerp position, per_seg frames per segment."""
    out = [keys[0]]
    for a, b in zip(keys[:-1], keys[1:]):
        sl = Slerp([0, 1], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))
        for s in np.linspace(0, 1, per_seg + 1)[1:]:
            m = np.eye(4)
            m[:3, :3] = sl([s]).as_matrix()[0]
            m[:3, 3] = (1 - s) * a[:3, 3] + s * b[:3, 3]
            out.append(m)
    return np.stack(out)


def tint(img, mask):
    a = img.astype(float)
    a[mask == 0] = 0.55 * a[mask == 0] + 0.45 * HIDDEN
    return a.clip(0, 255).astype(np.uint8)


def save(img, path, w=360):
    im = Image.fromarray(img)
    im.resize((w, int(im.height * w / im.width)), Image.LANCZOS).save(path, quality=90)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    proxy = P.WanProxy()
    sections = []
    for e in choose(E.index()):
        ep = E.load(e)
        tag = ep.id.replace("/", "_")
        side = 1 if sum(t.azimuth > 5 for t in ep.targets) >= sum(t.azimuth < -5 for t in ep.targets) else -1
        arc = sorted([t for t in ep.targets if side * t.azimuth > 5], key=lambda t: side * t.azimuth)
        keys = [np.eye(4)] + [t.rel_c2w for t in arc]
        cams = path_through(keys)
        frames = proxy.sample(ep.input, ep.K, cams, seed=0)
        imgs = [Image.fromarray(f).resize((360, 240)) for f in frames]
        imgs[0].save(OUT / f"{tag}_orbit.gif", save_all=True, append_images=imgs[1:], duration=90, loop=0)
        save(ep.input, OUT / f"{tag}_input.jpg", 480)
        cells = []
        for i, t in enumerate(arc):
            gen = frames[8 * (i + 1)]
            save(gen, OUT / f"{tag}_gen{i}.jpg")
            save(t.image, OUT / f"{tag}_real{i}.jpg")
            save(tint(t.image, t.mask), OUT / f"{tag}_mask{i}.jpg")
            cells.append(f"<tr><td>{t.azimuth:+.0f}° · {t.overlap:.0%} visible</td><td><img src='{tag}_gen{i}.jpg'></td>"
                         f"<td><img src='{tag}_real{i}.jpg'></td><td><img src='{tag}_mask{i}.jpg'></td></tr>")
        # as scored: near, middle, far targets
        order = sorted(range(len(ep.targets)), key=lambda k: abs(ep.targets[k].azimuth))
        pick = sorted({order[0], order[len(order) // 2], order[-1]})
        scored = []
        for k in pick:
            t = ep.targets[k]
            clip = proxy.sample(ep.input, ep.K, np.stack([np.eye(4)] + [t.rel_c2w] * 4), seed=1)
            gen = clip[-1]
            hid, vis, _ = E.cell_shares(t.mask)
            noises = noise_for(ep.id, k, (16, 2, P.SIZE[0] // 8, P.SIZE[1] // 8))[:len(LEVELS)]
            err = proxy.target_losses(ep.input, t.image, ep.K, t.rel_c2w, LEVELS, noises).cpu().numpy()
            lh = float(err[:, hid >= 0.5].mean()) if (hid >= 0.5).any() else float("nan")
            lv = float(err[:, vis >= 0.5].mean()) if (vis >= 0.5).any() else float("nan")
            save(gen, OUT / f"{tag}_sgen{k}.jpg")
            save(t.image, OUT / f"{tag}_sreal{k}.jpg")
            save(tint(t.image, t.mask), OUT / f"{tag}_smask{k}.jpg")
            scored.append(f"<tr><td>{t.azimuth:+.0f}° · {t.overlap:.0%} visible<br>loss hidden {lh:.3f} · visible {lv:.3f}</td>"
                          f"<td><img src='{tag}_sgen{k}.jpg'></td><td><img src='{tag}_sreal{k}.jpg'></td><td><img src='{tag}_smask{k}.jpg'></td></tr>")
        sections.append(f"""<h2>{html.escape(ep.source)} · {html.escape(ep.group)} · <code>{html.escape(ep.id)}</code></h2>
<div class=row><div><img src='{tag}_input.jpg'><p>Input image (all the model gets, plus cameras).</p></div>
<div><img src='{tag}_orbit.gif'><p>Proxy's generated video along the orbit ({len(cams)} frames).</p></div></div>
<h3>Generated frames at the targets' poses, against the real views</h3>
<table><tr><th>target</th><th>proxy (generated)</th><th>real</th><th>real, hidden from input in red</th></tr>{''.join(cells)}</table>
<h3>As scored: each target predicted on its own from the input</h3>
<table><tr><th>target</th><th>proxy (generated)</th><th>real</th><th>mask</th></tr>{''.join(scored)}</table>""")
        print("done", ep.id, flush=True)
    css = """body{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:0 auto;padding:20px 16px;background:#fcfcfb;color:#0b0b0b}
img{max-width:100%;border-radius:4px} table{border-collapse:collapse} td,th{padding:4px 6px;border-bottom:1px solid #e4e3de;vertical-align:top;font-size:13px}
.row{display:flex;gap:16px;flex-wrap:wrap} .row div{flex:1 1 360px} code{font-size:12px} p{color:#52514e}"""
    (OUT / "index.html").write_text(f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Proxy samples</title><style>{css}</style></head><body><h1>What the proxy predicts</h1>
<p>Wan2.1-Fun-V1.1-1.3B-Control-Camera, zero-shot (no synthetic data yet). Given one real image and camera poses, it generates the
views; the real views of the same scene are beside them. Red marks what the input image does not show: that part has to come from
the model's prior.</p>{''.join(sections)}</body></html>""")
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
