"""Phase 1 report: zero-shot loss of the proxy on the reference clips, its reliability, and samples.

Reads OUT/zero_shot_clips.jsonl (score_clips.py). With --samples, the proxy also generates the video
along a few real clips. Writes OUT/report/index.html with its images.

Scores per clip:
- hidden: mean over latent frames k >= 2 and all levels of log(hidden-region loss): how well the
  proxy predicts what the input does not show;
- visible: the same on visible regions;
- excess: hidden minus visible (log ratio). It removes much of a clip's own texture difficulty, since
  both regions come from the same frames.

Split-half reliability: each score computed from the first and from the second half of the noise draws,
correlated across clips (Spearman), and corrected to all the draws with Spearman-Brown, 2r / (1 + r).

src/proxy-model/.venv/bin/python src/proxy-model/phase1_report.py [--samples]
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
OUT = Path("/mnt/data/nathan.reilly/proxy-model/phase1")
CLIPS = Path("/mnt/data/nathan.reilly/proxy-model/clips_poc")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
SRC = {"scannetpp": ("ScanNet++ sweeps", "#2a78d6"), "dl3dv": ("DL3DV video", "#eb6834")}
HIDDEN_RGB = np.array([227, 73, 72])


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def clip_scores(r, draws):
    """hidden, visible, excess for one clip from the given draws (None when a region is missing)."""
    h, v = [], []
    for x in r["latents"]:
        if x["k"] < 2 or x["hidden"] is None or x["visible"] is None:
            continue
        h.append(np.log(np.array(x["hidden"])[draws]).mean())
        v.append(np.log(np.array(x["visible"])[draws]).mean())
    if not h:
        return None
    return float(np.mean(h)), float(np.mean(v)), float(np.mean(h) - np.mean(v))


def reliability(rows):
    """Split-half reliability of each score, over all clips and within each source (differences between
    the two sources alone would inflate the overall figure)."""
    out = {}
    nd = len(next(x["all"] for r in rows for x in r["latents"]))
    first, second = list(range(nd // 2)), list(range(nd // 2, nd))
    a = [clip_scores(r, first) for r in rows]
    b = [clip_scores(r, second) for r in rows]
    keep = [i for i in range(len(rows)) if a[i] and b[i]]
    for j, name in enumerate(("hidden", "visible", "excess")):
        x = np.array([a[i][j] for i in keep])
        y = np.array([b[i][j] for i in keep])
        rho = spearmanr(x, y)[0]
        out[name] = {"half": float(rho), "full": float(2 * rho / (1 + rho)), "n": len(keep), "x": x, "y": y}
        for s in SRC:
            m = np.array([rows[i]["source"] == s for i in keep])
            if m.sum() >= 5:
                rs = spearmanr(x[m], y[m])[0]
                out[name][s] = {"half": float(rs), "full": float(2 * rs / (1 + rs)), "n": int(m.sum())}
    return out


def charts(rows, rel, img: Path):
    files = {}
    # 1. reliability scatter
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), facecolor=SURFACE)
    for a_, name in zip(ax, ("hidden", "visible", "excess")):
        style(a_)
        r = rel[name]
        nd = len(next(x["all"] for rr in rows for x in rr["latents"]))
        src = [rows_i["source"] for rows_i in rows if clip_scores(rows_i, list(range(nd // 2))) and clip_scores(rows_i, list(range(nd // 2, nd)))]
        for s, (lab, col) in SRC.items():
            m = np.array([x == s for x in src])
            if m.any():
                a_.scatter(r["x"][m], r["y"][m], s=10, color=col, alpha=0.6, label=lab, edgecolor="none")
        lo, hi = min(r["x"].min(), r["y"].min()), max(r["x"].max(), r["y"].max())
        a_.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--")
        a_.set_title(f"{name}: split-half ρ {r['half']:.2f}, full {r['full']:.2f}", loc="left", fontsize=10, color=INK)
        a_.set_xlabel("score from the first half of the draws", color=INK2, fontsize=9)
        a_.set_ylabel("score from the second half", color=INK2, fontsize=9)
    ax[0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(img / "reliability.png", dpi=110, facecolor=SURFACE)
    plt.close(fig)
    files["reliability"] = "img/reliability.png"
    # 2. loss against turn, hidden vs visible, per source
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), facecolor=SURFACE)
    for a_, (s, (lab, col)) in zip(ax, SRC.items()):
        style(a_)
        bins = defaultdict(lambda: ([], []))
        for r in rows:
            if r["source"] != s:
                continue
            for x in r["latents"]:
                if x["hidden"] is None or x["visible"] is None:
                    continue
                b = int(x["turn_deg"] // 5) * 5
                bins[b][0].append(np.mean(x["hidden"]))
                bins[b][1].append(np.mean(x["visible"]))
        ks = sorted(k for k in bins if len(bins[k][0]) >= 5)
        if ks:
            a_.plot(ks, [np.median(bins[k][0]) for k in ks], color=col, lw=2, marker="o", ms=4, label="hidden from input")
            a_.plot(ks, [np.median(bins[k][1]) for k in ks], color=INK2, lw=2, marker="o", ms=4, label="visible in input")
        a_.set_title(f"{lab}: loss as the camera turns away", loc="left", fontsize=10, color=INK)
        a_.set_xlabel("camera turn from the input (degrees)", color=INK2, fontsize=9)
        a_.set_ylabel("median loss", color=INK2, fontsize=9)
        a_.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(img / "turn.png", dpi=110, facecolor=SURFACE)
    plt.close(fig)
    files["turn"] = "img/turn.png"
    # 3. loss by noise level
    fig, ax = plt.subplots(figsize=(6, 3.6), facecolor=SURFACE)
    style(ax)
    lv = np.array(rows[0]["levels"])
    for s, (lab, col) in SRC.items():
        H = [np.array(x["hidden"]).mean(0) for r in rows if r["source"] == s for x in r["latents"] if x["hidden"] is not None and x["k"] >= 2]
        V = [np.array(x["visible"]).mean(0) for r in rows if r["source"] == s for x in r["latents"] if x["visible"] is not None and x["k"] >= 2]
        if H:
            ax.plot(lv, np.median(H, 0), color=col, lw=2, label=f"{lab}, hidden")
            ax.plot(lv, np.median(V, 0), color=col, lw=1.5, ls="--", label=f"{lab}, visible")
    ax.set_xlabel("noise level σ", color=INK2, fontsize=9)
    ax.set_ylabel("median loss", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    ax.set_title("loss by noise level", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(img / "levels.png", dpi=110, facecolor=SURFACE)
    plt.close(fig)
    files["levels"] = "img/levels.png"
    # 4. zero-shot by group: what the prior already handles
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=SURFACE, gridspec_kw={"wspace": 0.6})
    for a_, (s, (lab, col)) in zip(ax, SRC.items()):
        a_.set_facecolor(SURFACE)
        g = defaultdict(list)
        for r in rows:
            sc = clip_scores(r, list(range(len(r["latents"][0]["all"]))))
            if r["source"] == s and sc:
                g[r["group"]].append(sc[2])
        names = sorted(g, key=lambda k: np.median(g[k]))
        for i, n in enumerate(names):
            a_.scatter(g[n], [i] * len(g[n]), s=12, color=col, alpha=0.55, edgecolor="none")
            a_.plot([np.median(g[n])] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        a_.set_yticks(range(len(names)), [f"{n.replace('_', ' ')} ({len(g[n])})" for n in names], fontsize=8.5, color=INK)
        for side in ("top", "right", "left"):
            a_.spines[side].set_visible(False)
        a_.spines["bottom"].set_color(GRID)
        a_.tick_params(axis="x", colors=INK2, labelsize=8.5)
        a_.set_xlabel("excess: log(hidden loss / visible loss); higher = unseen content harder for the prior", color=INK2, fontsize=8.5)
        a_.set_title(f"{lab}: zero-shot difficulty of unseen content, per group (bar: median)", loc="left", fontsize=10, color=INK)
    fig.savefig(img / "groups.png", dpi=110, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    files["groups"] = "img/groups.png"
    return files


def samples(rows, img: Path, n_per=2):
    """The proxy's generation along real clips, next to the real frames with masks."""
    import proxy_wan as P
    from score_clips import load_clip
    proxy = P.WanProxy()
    picks = []
    for s in SRC:
        rs = sorted((r for r in rows if r["source"] == s), key=lambda r: r["clip"])
        picks += rs[:: max(1, len(rs) // n_per)][:n_per]
    parts = []
    for r in picks:
        m, frames, masks, K, rels = load_clip(CLIPS / r["clip"])
        gen = proxy.sample(frames[0], K, rels, seed=0)
        tag = r["clip"].replace("/", "_")
        cells = []
        for f in (8, 16, 24, 32):
            real = frames[f].astype(float)
            mk = masks[f - 1]
            tinted = real.copy()
            tinted[mk == 0] = 0.55 * tinted[mk == 0] + 0.45 * HIDDEN_RGB
            for nm, im in (("g", gen[f]), ("r", frames[f]), ("m", tinted.astype(np.uint8))):
                Image.fromarray(im).resize((300, 200), Image.LANCZOS).save(img / f"{tag}_{nm}{f}.jpg", quality=88)
            cells.append(f"<tr><td>frame {f}<br>turn {m['turn_deg'][f]:.0f}°<br>{m['hidden_share'][f - 1]:.0%} hidden</td>"
                         f"<td><img src='img/{tag}_g{f}.jpg'></td><td><img src='img/{tag}_r{f}.jpg'></td><td><img src='img/{tag}_m{f}.jpg'></td></tr>")
        Image.fromarray(frames[0]).resize((360, 240), Image.LANCZOS).save(img / f"{tag}_in.jpg", quality=88)
        both = [Image.fromarray(np.concatenate([g, f], 1)).resize((480, 160)) for g, f in zip(gen, frames)]
        both[0].save(img / f"{tag}.gif", save_all=True, append_images=both[1:], duration=100, loop=0)
        parts.append(f"""<h3>{SRC[r['source']][0]} · {html.escape(r['group'])} · <code>{html.escape(r['clip'])}</code></h3>
<div class=row><div><img src='img/{tag}_in.jpg'><p>Input frame.</p></div><div><img src='img/{tag}.gif'><p>Left: proxy's video along the
real camera path. Right: the real frames.</p></div></div>
<table><tr><th></th><th>proxy (generated)</th><th>real</th><th>real, hidden from input in red</th></tr>{''.join(cells)}</table>""")
        print("sample", r["clip"], flush=True)
    return "".join(parts)


CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:0 auto;padding:20px 16px;background:#fcfcfb;color:#0b0b0b}
h2{border-top:1px solid #e4e3de;padding-top:18px;margin-top:32px} img{max-width:100%;border-radius:4px}
table{border-collapse:collapse} td,th{padding:4px 6px;border-bottom:1px solid #e4e3de;vertical-align:top;font-size:13px}
.row{display:flex;gap:16px;flex-wrap:wrap} .row div{flex:1 1 360px} code{font-size:12px} p,li{color:#52514e;max-width:85ch}
.stats{display:flex;gap:12px;flex-wrap:wrap} .stat{border:1px solid #e4e3de;border-radius:8px;padding:8px 14px;background:#fff}
.stat b{display:block;font-size:22px}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--samples", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.out / "zero_shot_clips.jsonl")]
    rep = a.out / "report"
    img = rep / "img"
    img.mkdir(parents=True, exist_ok=True)
    rel = reliability(rows)
    files = charts(rows, rel, img)
    samp = samples(rows, img) if a.samples else ""
    n_src = {s: sum(r["source"] == s for r in rows) for s in SRC}
    summary = {k: {kk: v[kk] for kk in ("half", "full", "n", *SRC) if kk in v} for k, v in rel.items()}
    rel_rows = "".join(f"<tr><td>{k}</td><td>{v['full']:.2f}</td>" + "".join(
        f"<td>{v[s]['full']:.2f} (n={v[s]['n']})</td>" if s in v else "<td>–</td>" for s in SRC) + "</tr>" for k, v in rel.items())
    (rep / "reliability.json").write_text(json.dumps(summary, indent=1))
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Phase 1: zero-shot</title><style>{CSS}</style></head><body>
<h1>Phase 1: the pretrained proxy on the reference, before any synthetic data</h1>
<p>Proxy: Wan2.1-Fun-V1.1-1.3B-Control-Camera. Each reference clip is an input frame plus 32 real frames along a smooth camera path
(ScanNet++: 48° panorama sweeps; DL3DV: real video turning at most 2.5° per frame). The proxy denoises the clip from the input frame
and the camera path; its loss is split into regions the input shows (visible) and regions it doesn't (hidden).</p>
<div class=stats><div class=stat><b>{len(rows)}</b>clips scored</div><div class=stat><b>{n_src['scannetpp']}</b>ScanNet++ sweeps</div>
<div class=stat><b>{n_src['dl3dv']}</b>DL3DV clips</div><div class=stat><b>{min(rel['hidden'].get(s, {'full': float('nan')})['full'] for s in SRC):.2f}</b>reliability, hidden score (worse source)</div>
<div class=stat><b>{min(rel['excess'].get(s, {'full': float('nan')})['full'] for s in SRC):.2f}</b>reliability, excess score (worse source)</div></div>
<h2>Is the per-clip score reliable?</h2>
<p>Each clip's score is computed twice, from two independent halves of its noise draws. If the two agree across clips, differences
between clips are real rather than sampling noise. "Full" is the reliability of the score from all the draws (Spearman-Brown).</p>
<img src="{files['reliability']}">
<table><tr><th>score</th><th>all clips</th><th>within ScanNet++</th><th>within DL3DV</th></tr>{rel_rows}</table>
<p>Within-source figures are the ones that matter: differences between the two sources alone would make the overall figure look better.</p>
<h2>Does the loss behave?</h2>
<p>Hidden regions should be harder than visible ones, and both should get harder as the camera turns away from the input.</p>
<img src="{files['turn']}"><img src="{files['levels']}">
<h2>What the prior already handles</h2>
<p>Excess = log(hidden loss / visible loss) per clip: how much harder the unseen part is than the seen part of the same frames.
Low: the pretrained proxy already predicts that kind of scene's unseen content well. High: synthetic data has the most to add.</p>
<img src="{files['groups']}">
{'<h2>What the proxy generates along real clips</h2>' + samp if samp else ''}
<h2>What didn't work</h2>
<p>The first attempt scored sparse orbit targets reached in one jump; the proxy can't follow such jumps. See
<a href="../preview/index.html">the first preview</a>.</p>
</body></html>"""
    (rep / "index.html").write_text(page)
    print(json.dumps(summary, indent=1))
    print(rep / "index.html")


if __name__ == "__main__":
    main()
