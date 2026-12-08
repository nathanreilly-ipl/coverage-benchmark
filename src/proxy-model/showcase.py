"""Showcase of the reference episodes: a local HTML page with examples and charts.

Writes OUT/showcase/index.html with its images under OUT/showcase/img/. The page holds dataset
images (ScanNet++, DL3DV: non-commercial terms), so it stays local.

uv run python src/proxy-model/showcase.py [--out /mnt/data/nathan.reilly/proxy-model/reference_poc]
then view it, e.g.:  cd OUT && python3 -m http.server 8766   (forward the port in VS Code)
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

OUT = Path("/mnt/data/nathan.reilly/proxy-model/reference_poc")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
SRC_COLOUR = {"scannetpp": "#2a78d6", "dl3dv": "#eb6834"}
SRC_NAME = {"scannetpp": "ScanNet++", "dl3dv": "DL3DV-10K"}
HIDDEN = np.array([227, 73, 72])        # red: target pixels not visible from the input
UNKNOWN = np.array([150, 150, 150])


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def thumb(src: Path, dst: Path, width=360, mask: Path | None = None):
    im = Image.open(src).convert("RGB")
    if mask is not None:
        a = np.array(im).astype(float)
        m = np.array(Image.open(mask))
        a[m == 0] = 0.55 * a[m == 0] + 0.45 * HIDDEN
        a[m == 128] = 0.5 * a[m == 128] + 0.5 * UNKNOWN
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    h = int(im.height * width / im.width)
    im.resize((width, h), Image.LANCZOS).save(dst, quality=88)


def orbit_gif(ep_dir: Path, meta: dict, dst: Path, width=480):
    """Input, then targets in azimuth order, as an animation."""
    files = [ep_dir / meta["input"]["file"]] + [ep_dir / t["file"] for t in sorted(meta["targets"], key=lambda t: t["azimuth_deg"])]
    frames = []
    for f in files:
        im = Image.open(f).convert("RGB")
        frames.append(im.resize((width, int(im.height * width / im.width)), Image.LANCZOS))
    frames[0].save(dst, save_all=True, append_images=frames[1:], duration=600, loop=0)


def topdown(meta: dict, all_c2w: np.ndarray | None, dst: Path):
    """Cameras seen from above: the subject (star), the input (black), targets coloured by azimuth."""
    up = np.array(meta.get("up", [0, 0, 1.0]))
    cin = np.array(meta["input"]["c2w"])
    if meta["kind"] == "orbit":
        centre = np.array(meta["subject"])
    else:
        centre = cin[:3, 3]
    ref = cin[:3, 2] if meta["kind"] == "rotation" else cin[:3, 3] - centre
    ref = ref - (ref @ up) * up
    e1 = ref / np.linalg.norm(ref)
    e2 = np.cross(up, e1)
    P = lambda x: np.array([(x - centre) @ e2, (x - centre) @ e1])
    fig, ax = plt.subplots(figsize=(4.2, 4.2), facecolor=SURFACE)
    style(ax)
    if all_c2w is not None:
        pts = np.array([P(c[:3, 3]) for c in all_c2w])
        ax.scatter(pts[:, 0], pts[:, 1], s=4, color=GRID, label="all cameras")
    cmap = plt.get_cmap("twilight_shifted")
    span = 1.0
    for t in meta["targets"]:
        c = np.array(t["c2w"])
        p, f = P(c[:3, 3]), P(c[:3, 3] + c[:3, 2]) - P(c[:3, 3])
        col = cmap((t["azimuth_deg"] + 180) / 360)
        if meta["kind"] == "rotation":
            ax.annotate("", xy=f * 0.9, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5))
        else:
            ax.scatter(*p, s=40, color=col, zorder=3, edgecolor=SURFACE)
            ax.annotate("", xy=p + f * 0.35 * np.linalg.norm(p), xytext=p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))
            span = max(span, np.abs(p).max())
    p, f = P(cin[:3, 3]), P(cin[:3, 3] + cin[:3, 2]) - P(cin[:3, 3])
    if meta["kind"] == "rotation":
        ax.annotate("", xy=f * 1.1, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.5))
        ax.scatter(0, 0, s=60, color=INK, zorder=4, label="camera (fixed)")
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    else:
        ax.scatter(*p, s=70, color=INK, marker="s", zorder=4, label="input camera")
        ax.annotate("", xy=p + f * 0.35 * np.linalg.norm(p), xytext=p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
        ax.scatter(0, 0, s=160, marker="*", color="#eda100", edgecolor=INK, zorder=5, label="subject point")
        lim = span * 1.35
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=7.5, frameon=False, labelcolor=INK2)
    ax.set_title("seen from above (arrows: view directions)", fontsize=9, color=INK2, loc="left")
    fig.tight_layout()
    fig.savefig(dst, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def charts(eps: list[dict], scenes: list[dict], img: Path):
    out = {}
    # 1. composition: episodes per source and kind, and scenes tried vs kept
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), facecolor=SURFACE)
    for a in ax:
        style(a)
    keys = [("scannetpp", "orbit"), ("scannetpp", "rotation"), ("dl3dv", "orbit")]
    cnt = Counter((e["source"], e["kind"]) for e in eps)
    labels = [f"{SRC_NAME[s]}\n{k}" for s, k in keys]
    ax[0].bar(labels, [cnt[k] for k in keys], color=[SRC_COLOUR[s] for s, _ in keys], width=0.55)
    for x, k in enumerate(keys):
        ax[0].text(x, cnt[k], str(cnt[k]), ha="center", va="bottom", fontsize=9, color=INK2)
    ax[0].set_title("episodes by source and kind", loc="left", fontsize=10, color=INK)
    tried = Counter(s["source"] for s in scenes if "depth_check" in s)
    kept = Counter(s["source"] for s in scenes if s.get("episodes"))
    srcs = ["scannetpp", "dl3dv"]
    x = np.arange(len(srcs))
    ax[1].bar(x - 0.15, [tried[s] for s in srcs], width=0.3, color=GRID, label="scenes tried")
    ax[1].bar(x + 0.15, [kept[s] for s in srcs], width=0.3, color=[SRC_COLOUR[s] for s in srcs], label="scenes kept")
    ax[1].set_xticks(x, [SRC_NAME[s] for s in srcs])
    ax[1].legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    ax[1].set_title("scenes tried and kept (DL3DV: depth check)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(img / "composition.png", dpi=110, facecolor=SURFACE)
    plt.close(fig)
    out["composition"] = "img/composition.png"
    # 2. orbit azimuth span per source; 3. overlap against |azimuth|
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), facecolor=SURFACE)
    for a in ax:
        style(a)
    bins = np.arange(0, 380, 20)
    for s in srcs:
        spans = [e["azimuth_span_deg"] for e in eps if e["source"] == s and e["kind"] == "orbit"]
        if spans:
            ax[0].hist(spans, bins=bins, color=SRC_COLOUR[s], alpha=0.75, label=f"{SRC_NAME[s]} ({len(spans)})", rwidth=0.9)
    ax[0].set_xlabel("azimuth span of the orbit (degrees)", color=INK2, fontsize=9)
    ax[0].set_ylabel("episodes", color=INK2, fontsize=9)
    if ax[0].get_legend_handles_labels()[0]:
        ax[0].legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    ax[0].set_title("how far round the orbits reach", loc="left", fontsize=10, color=INK)
    for s, k, mk in [("scannetpp", "orbit", "o"), ("dl3dv", "orbit", "o"), ("scannetpp", "rotation", "^")]:
        xs, ys = [], []
        for e in eps:
            if e["source"] == s and e["kind"] == k:
                xs += [abs(a) for a in e["azimuths"]]
                ys += e["overlaps"]
        if xs:
            ax[1].scatter(xs, ys, s=16 if mk == "o" else 22, marker=mk, color=SRC_COLOUR[s], alpha=0.75 if mk == "o" else 0.45,
                          label=f"{SRC_NAME[s]} {k}", edgecolor=SURFACE, linewidth=0.4)
    ax[1].set_xlabel("|azimuth| of the target from the input (degrees)", color=INK2, fontsize=9)
    ax[1].set_ylabel("share of target visible in input", color=INK2, fontsize=9)
    ax[1].set_ylim(-0.03, 1.03)
    if ax[1].get_legend_handles_labels()[0]:
        ax[1].legend(frameon=False, fontsize=8, labelcolor=INK2)
    ax[1].set_title("overlap falls as the view turns away", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(img / "angles.png", dpi=110, facecolor=SURFACE)
    plt.close(fig)
    out["angles"] = "img/angles.png"
    # 4. episodes per scene group, per source; DL3DV depth check per group
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.6), facecolor=SURFACE, gridspec_kw={"wspace": 0.9})
    for a, src in zip(ax[:2], srcs):
        a.set_facecolor(SURFACE)
        g = Counter(e["group"] for e in eps if e["source"] == src)
        names = sorted(g, key=lambda k: g[k])
        a.barh(range(len(names)), [g[n] for n in names], color=SRC_COLOUR[src], height=0.62)
        for i, n in enumerate(names):
            a.text(g[n] + 0.3, i, str(g[n]), va="center", fontsize=8.5, color=INK2)
        a.set_yticks(range(len(names)), [n.replace("_", " ") for n in names], fontsize=8.5, color=INK)
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
        a.spines["bottom"].set_color(GRID)
        a.tick_params(axis="x", colors=INK2, labelsize=8.5)
        a.set_title(f"{SRC_NAME[src]}: episodes per group", loc="left", fontsize=10, color=INK)
    a = ax[2]
    a.set_facecolor(SURFACE)
    tried, passed = Counter(), Counter()
    for sc in scenes:
        if sc["source"] == "dl3dv" and "depth_check" in sc:
            tried[sc["group"]] += 1
            passed[sc["group"]] += bool(sc["depth_check"]["pass"])
    names = sorted(tried, key=lambda k: passed[k] / tried[k])
    rate = [passed[n] / tried[n] for n in names]
    a.barh(range(len(names)), rate, color=SRC_COLOUR["dl3dv"], height=0.62)
    for i, n in enumerate(names):
        a.text(rate[i] + 0.02, i, f"{passed[n]}/{tried[n]}", va="center", fontsize=8.5, color=INK2)
    a.set_yticks(range(len(names)), names, fontsize=8.5, color=INK)
    a.set_xlim(0, 1.25)
    for side in ("top", "right", "left"):
        a.spines[side].set_visible(False)
    a.spines["bottom"].set_color(GRID)
    a.tick_params(axis="x", colors=INK2, labelsize=8.5)
    a.set_title("DL3DV: scenes passing the depth check", loc="left", fontsize=10, color=INK)
    fig.savefig(img / "groups.png", dpi=110, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    out["groups"] = "img/groups.png"
    return out


CSS = """
:root { --bg:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3de; --card:#ffffff; --accent:#2a78d6; }
@media (prefers-color-scheme: dark) { :root { --bg:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --line:#3a3a37; --card:#222220; --accent:#3987e5; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; }
main { max-width:1180px; margin:0 auto; padding:24px 16px 64px; }
h1 { font-size:26px; margin:0 0 4px; } h2 { font-size:20px; margin:36px 0 8px; border-top:1px solid var(--line); padding-top:20px; }
h3 { font-size:16px; margin:22px 0 6px; } p, li { color:var(--ink2); max-width:80ch; } code { font-size:13px; }
.lede { font-size:16px; } .stats { display:flex; gap:12px; flex-wrap:wrap; margin:16px 0; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 14px; min-width:140px; }
.stat b { display:block; font-size:22px; color:var(--ink); } .stat span { font-size:12.5px; color:var(--ink2); }
.chart { width:100%; max-width:1000px; border:1px solid var(--line); border-radius:8px; background:#fcfcfb; }
.ep { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; margin:14px 0; }
.ep-head { display:flex; gap:16px; flex-wrap:wrap; align-items:flex-start; }
.ep-head img { border-radius:6px; } .input img { width:420px; max-width:100%; } .map img { width:300px; max-width:100%; }
.gif img { width:420px; max-width:100%; }
.strip { display:flex; gap:8px; overflow-x:auto; padding:8px 0; }
.strip figure { margin:0; flex:0 0 auto; } .strip img { width:180px; border-radius:4px; display:block; }
.strip figcaption { font-size:11.5px; color:var(--ink2); text-align:center; }
.tag { display:inline-block; font-size:12px; padding:1px 8px; border-radius:10px; border:1px solid var(--line); color:var(--ink2); margin-right:6px; }
.legend-sw { display:inline-block; width:11px; height:11px; border-radius:2px; vertical-align:-1px; margin:0 4px 0 10px; }
table { border-collapse:collapse; width:100%; font-size:13px; } th, td { border-bottom:1px solid var(--line); padding:5px 8px; text-align:left; }
th { color:var(--ink2); font-weight:600; } td.num { text-align:right; font-variant-numeric:tabular-nums; }
.wrap { overflow-x:auto; }
.gallery { display:grid; grid-template-columns:repeat(auto-fill, minmax(170px, 1fr)); gap:8px; }
.gallery figure { margin:0; } .gallery img { width:100%; border-radius:4px; display:block; }
.gallery figcaption { font-size:11px; color:var(--ink2); }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--examples", type=int, default=2, help="example episodes per source and kind")
    ap.add_argument("--name", default="showcase", help="folder under --out for the page")
    a = ap.parse_args()
    root = a.out
    sc_dir = root / a.name
    img = sc_dir / "img"
    img.mkdir(parents=True, exist_ok=True)
    def read_jsonl(path):
        out = []
        for line in open(path):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:      # a line still being written
                pass
        return out
    eps = read_jsonl(root / "episodes.jsonl")
    scenes = read_jsonl(root / "scenes.jsonl")
    eps = [e for e in eps if (root / "episodes" / e["source"] / e["scene"].replace("/", "_") / e["id"].split("/")[-1] / "meta.json").exists()]
    metas = {}
    for e in eps:
        d = root / "episodes" / e["source"] / e["scene"].replace("/", "_") / e["id"].split("/")[-1]
        metas[e["id"]] = (d, json.loads((d / "meta.json").read_text()))
    ch = charts(eps, scenes, img)

    # examples: the widest orbits and the first rotations, per source
    groups = defaultdict(list)
    for e in eps:
        groups[(e["source"], e["kind"])].append(e)
    examples = []
    for key in [("scannetpp", "orbit"), ("scannetpp", "rotation"), ("dl3dv", "orbit")]:
        es = sorted(groups.get(key, []), key=lambda e: -e["azimuth_span_deg"] - 3 * e["n_targets"])
        seen_scenes = set()
        for e in es:
            if e["scene"] in seen_scenes:
                continue
            seen_scenes.add(e["scene"])
            examples.append(e)
            if sum(x["source"] == key[0] and x["kind"] == key[1] for x in examples) >= a.examples:
                break

    parts = []
    for e in examples:
        d, m = metas[e["id"]]
        tag = e["id"].replace("/", "__")
        thumb(d / m["input"]["file"], img / f"{tag}_input.jpg", width=640)
        all_c2w = None
        if m["kind"] == "orbit":
            if e["source"] == "scannetpp":
                import sys
                sys.path.insert(0, str(Path(__file__).parent))
                import scannetpp as SPP
                all_c2w = SPP.load(e["scene"]).c2w
            else:
                cams = json.loads((Path("/mnt/data/scene4d/DL3DV-GS") / e["scene"] / "cameras.json").read_text())
                all_c2w = np.array([np.block([[np.array(c["rotation"]), np.array(c["position"])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for c in cams])
        topdown(m, all_c2w, img / f"{tag}_map.png")
        orbit_gif(d, m, img / f"{tag}_orbit.gif")
        figs, figs_m = [], []
        for k, t in enumerate(sorted(m["targets"], key=lambda t: t["azimuth_deg"])):
            thumb(d / t["file"], img / f"{tag}_t{k:02d}.jpg", width=300)
            thumb(d / t["file"], img / f"{tag}_m{k:02d}.jpg", width=300, mask=d / t["mask"])
            cap = f"{t['azimuth_deg']:+.0f}° · {t['overlap']:.0%} visible"
            figs.append(f'<figure><img src="img/{tag}_t{k:02d}.jpg" alt="target at azimuth {t["azimuth_deg"]:.0f}"><figcaption>{cap}</figcaption></figure>')
            figs_m.append(f'<figure><img src="img/{tag}_m{k:02d}.jpg" alt="mask at azimuth {t["azimuth_deg"]:.0f}"><figcaption>{cap}</figcaption></figure>')
        labels = m.get("labels", {})
        cat = labels.get("category") or labels.get("scene_type_group") or m["group"]
        kind_note = ("orbit round a subject point (the star): real photos that keep the point in view from other angles"
                     if m["kind"] == "orbit" else
                     "camera fixed, rotating in 30° steps: crops of a real 360° panorama")
        dc = m.get("depth_check", {})
        parts.append(f"""
<div class="ep">
  <h3>{SRC_NAME[e['source']]} · {html.escape(str(cat))} · {m['kind']}</h3>
  <p><span class="tag">{html.escape(e['scene'][:30])}</span><span class="tag">{len(m['targets'])} targets</span>
  <span class="tag">span {m['azimuth_span_deg']:.0f}°</span><span class="tag">depth check {dc.get('err', float('nan')):.1f}/255</span> {kind_note}.</p>
  <div class="ep-head">
    <div class="input"><img src="img/{tag}_input.jpg" alt="input image"><p>Input: the one image the model would get.</p></div>
    <div class="gif"><img src="img/{tag}_orbit.gif" alt="orbit animation"><p>The real views, input first, then by azimuth.</p></div>
    <div class="map"><img src="img/{tag}_map.png" alt="cameras seen from above"></div>
  </div>
  <p><b>Targets</b> (what the model should produce), ordered by azimuth:</p>
  <div class="strip">{''.join(figs)}</div>
  <p><b>Masks</b>: <span class="legend-sw" style="background:rgb{tuple(HIDDEN)}"></span>hidden from the input (must be hallucinated)
  <span class="legend-sw" style="background:rgb{tuple(UNKNOWN)}"></span>no depth.</p>
  <div class="strip">{''.join(figs_m)}</div>
</div>""")

    # gallery: a seeded sample of inputs per source
    import random
    gallery = []
    for src in ("scannetpp", "dl3dv"):
        pool = [e for e in eps if e["source"] == src]
        random.Random(0).shuffle(pool)
        cells = []
        for e in pool[:30]:
            d, m = metas[e["id"]]
            tag = e["id"].replace("/", "__")
            thumb(d / m["input"]["file"], img / f"gal_{tag}.jpg", width=240)
            lab = m.get("labels", {})
            cap = (lab.get("category") or m["group"]).replace("_", " ")
            cells.append(f'<figure><img src="img/gal_{tag}.jpg" alt="input"><figcaption>{html.escape(cap)} · {m["kind"]}</figcaption></figure>')
        gallery.append(f"<h3>{SRC_NAME[src]} ({len(pool)} episodes; 30 shown)</h3><div class=gallery>{''.join(cells)}</div>")
    ps = Counter()
    for sc in scenes:
        for k, v in (sc.get("person_screen") or {}).items():
            ps[k] += v

    rows = []
    for e in eps:
        d, m = metas[e["id"]]
        ov = e["overlaps"]
        rows.append(f"<tr><td>{SRC_NAME[e['source']]}</td><td><code>{html.escape(e['scene'][:24])}</code></td><td>{html.escape(e['group'])}</td>"
                    f"<td>{e['kind']}</td><td class=num>{e['n_targets']}</td><td class=num>{e['azimuth_span_deg']:.0f}°</td>"
                    f"<td class=num>{min(ov):.2f}–{max(ov):.2f}</td><td><code>{html.escape(str(d.relative_to(root)))}</code></td></tr>")
    qc_rows = []
    for s in scenes:
        if "depth_check" not in s:
            qc_rows.append(f"<tr><td>{SRC_NAME[s['source']]}</td><td><code>{html.escape(s['scene'][:24])}</code></td><td colspan=4>skipped: {html.escape(s.get('skipped', ''))}</td></tr>")
            continue
        q = s["depth_check"]
        qc_rows.append(f"<tr><td>{SRC_NAME[s['source']]}</td><td><code>{html.escape(s['scene'][:24])}</code></td><td>{html.escape(s.get('group', ''))}</td>"
                       f"<td class=num>{q['err']:.1f}</td><td class=num>{q['visible']:.2f}</td><td>{'pass' if q['pass'] else 'fail'} · {s.get('episodes', 0)} episodes</td></tr>")

    n_src = Counter(e["source"] for e in eps)
    n_targets = sum(e["n_targets"] for e in eps)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reference episodes</title><style>{CSS}</style></head><body><main>
<h1>Reference episodes: phase 0 (proof of concept)</h1>
<p class="lede">Real scenes cut into episodes that mirror the STDM's static stage: <b>one input image</b>, then <b>real views of the same
scene around a point in it</b>. A proxy model will be scored on how well it predicts the targets from the input, and the mask on
each target says which pixels the input already shows and which the model has to hallucinate.</p>
<div class="stats">
  <div class="stat"><b>{len(eps)}</b><span>episodes</span></div>
  <div class="stat"><b>{n_targets}</b><span>target views</span></div>
  <div class="stat"><b>{n_src.get('scannetpp', 0)}</b><span>ScanNet++ episodes</span></div>
  <div class="stat"><b>{n_src.get('dl3dv', 0)}</b><span>DL3DV-10K episodes</span></div>
  <div class="stat"><b>{len({e['scene'] for e in eps})}</b><span>scenes</span></div>
  <div class="stat"><b>{ps['inputs_with_person']} / {ps['targets_with_person']}</b><span>inputs / targets dropped for a person</span></div>
</div>
<h2>Two kinds of episode</h2>
<ul>
<li><b>Orbit.</b> The subject point is where the input's centre ray meets the scene. Targets are other real photos (ScanNet++ DSLR,
DL3DV video frames) that keep that point near their centre, at 0.6–1.6× the input's distance, one per 20° of azimuth round it.</li>
<li><b>Rotation</b> (ScanNet++ only). The camera stays at a laser-scanner position and turns in 30° steps; every view is a crop of a
real 360° panorama. No subject, but the same task: predict what the rest of the scene looks like.</li>
</ul>
<p>No people: every input and target went through the benchmark's person detector (RT-DETR, the same one
that filtered the Places365 reference); an input with a person skips the episode, a target with one is dropped.</p>
<p>Depth for the masks: ScanNet++'s laser-scan mesh; for DL3DV, the scene's Gaussian splat, accepted only when a frame warped
10° away matches the real frame (median error ≤ 18/255).</p>
<h2>Composition</h2>
<img class="chart" src="{ch['composition']}" alt="episodes by source and kind; scenes tried and kept">
<img class="chart" src="{ch['angles']}" alt="orbit spans; overlap against azimuth">
<img class="chart" src="{ch['groups']}" alt="episodes per group; DL3DV depth check per group">
<h2>Gallery of inputs</h2>
{''.join(gallery)}
<h2>Examples</h2>
{''.join(parts)}
<h2>Depth check, per scene</h2>
<div class="wrap"><table><tr><th>source</th><th>scene</th><th>group</th><th>error /255</th><th>visible</th><th>result</th></tr>{''.join(qc_rows)}</table></div>
<h2>All episodes</h2>
<div class="wrap"><table><tr><th>source</th><th>scene</th><th>group</th><th>kind</th><th>targets</th><th>span</th><th>overlap</th><th>folder</th></tr>{''.join(rows)}</table></div>
</main></body></html>"""
    (sc_dir / "index.html").write_text(page)
    print(sc_dir / "index.html")


if __name__ == "__main__":
    main()
