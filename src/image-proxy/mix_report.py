"""Image proxy, step 1b report: how much of a category a training set needs.

Reads block a and block b scores (score.py) of the mixed designs (designs.MIX), the step 1 runs and the
pretrained model. The analysis was fixed in PLAN.md ("Step 1b") before any mixed design was scored.

A photo's score is its mean log loss on the hidden half. Its **gap** under a run is its score minus its
mean score under the three full runs (the floor), times 100: +0.1 is 0.1% more loss than the floor.
A **cell** is one run and one test category: the mean gap of that category's test photos.

.venv/bin/python src/image-proxy/mix_report.py
Out: ROOT/report/mix.html, mix_summary.json, img/mix_*.png, img/mix_samples_*.jpg
     (works on whatever is scored so far, and says what is missing)
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import designs as G  # noqa: E402
import model as M  # noqa: E402
import score as S  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a94"
CATS = D.TRAIN + D.TEST_ONLY
LEVELS = sorted(set(G.MIX_LEVELS))
FULL = [f"all_s{s}" for s in (0, 1, 2)]
LEAVE = {c: f"no_{c}_s0" for c in D.TRAIN}
CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:1250px;margin:0 auto;padding:20px 16px;background:#fcfcfb;color:#0b0b0b}
h2{border-top:1px solid #e4e3de;padding-top:18px;margin-top:32px} img{max-width:100%;border-radius:4px}
table{border-collapse:collapse} td,th{padding:4px 9px;border-bottom:1px solid #e4e3de;vertical-align:top;font-size:13px;text-align:right}
td:first-child,th:first-child{text-align:left} p,li{color:#52514e;max-width:85ch} small{color:#52514e}
.scroll{overflow-x:auto} .samples td{padding:2px;border:0} .samples img{width:150px;display:block;border-radius:2px}
.samples th{font-size:11px;text-align:center;max-width:150px}
.stats{display:flex;gap:12px;flex-wrap:wrap} .stat{border:1px solid #e4e3de;border-radius:8px;padding:8px 14px;background:#fff}
.stat b{display:block;font-size:22px}"""


def photo_score(run: str, block: str, draws=slice(None)):
    p = S.scores_dir(block) / f"{run}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return np.log(z["hidden"][..., draws]).mean(axis=(1, 2, 3))


def scores(run: str, blocks: str):
    """A photo's score over the blocks asked for ("a", "b" or "ab"), or None if one is missing."""
    got = [photo_score(run, b) for b in blocks]
    return None if any(g is None for g in got) else np.mean(got, 0)


def boot(values, stat=np.mean, n=2000, seed=0):
    """A statistic of the rows of `values` with a 95% interval from resampling rows."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    bs = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(stat(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def analyse(blocks: str) -> dict | None:
    """Everything the report states, for one choice of scoring blocks. None if the floor is not scored."""
    base = np.load(S.scores_dir("a") / "pretrained.npz")
    cat = base["category"]
    is_cat = {c: cat == c for c in CATS}
    full = {r: scores(r, blocks) for r in FULL}
    if any(v is None for v in full.values()):
        return None
    floor = np.mean(list(full.values()), 0)

    def cells(s: np.ndarray, ref: np.ndarray = floor) -> dict:
        return {c: float(100 * (s - ref)[m].mean()) for c, m in is_cat.items()}

    out = {"blocks": blocks, "photos": {c: int(m.sum()) for c, m in is_cat.items()}}
    pre = scores("pretrained", blocks)
    if pre is not None:
        out["floor_gain"] = {c: float(100 * (floor - pre)[m].mean()) for c, m in is_cat.items()}
    # seed noise of a cell: one full run against the mean of the other two
    null = [v for r in FULL for c, v in cells(full[r], np.mean([full[x] for x in FULL if x != r], 0)).items() if c in D.TRAIN]
    out["null_sd"] = float(np.std(null))

    table = {}                                            # step 1: left-out category -> test category
    for c, r in LEAVE.items():
        s = scores(r, blocks)
        if s is not None:
            table[c] = cells(s)
    out["step1_table"] = table
    mix = {}
    for r, d in G.MIX.items():
        s = scores(r, blocks)
        if s is not None:
            mix[r] = {"reduced": d["reduced"], "counts": d["counts"], "cells": cells(s)}
    out["mix"] = mix
    out["missing"] = [r for r in G.MIX if r not in mix]
    if not mix or len(table) < len(D.TRAIN):
        return out

    # 1. dose curve: a reduced category's own cell against its count
    own = [{"run": r, "category": c, "count": n, "gap": v["cells"][c], "step1": table[c][c]}
           for r, v in mix.items() for c, n in v["reduced"].items()]
    out["own_cells"] = own
    curve = {}
    for n in LEVELS:
        rows = np.array([[o["gap"], o["step1"]] for o in own if o["count"] == n])
        if len(rows) < 2:
            continue
        curve[n] = {"cells": len(rows), "gap": boot(rows[:, 0]), "share": boot(rows, lambda v: v[:, 0].sum() / v[:, 1].sum())}
    out["curve"] = curve
    out["step1_mean"] = float(np.mean([table[c][c] for c in D.TRAIN]))
    pts = [(n, curve[n]["share"][0]) for n in LEVELS if n in curve and n > 0]
    half = None
    if pts and pts[0][1] < 0.5:
        half = f"under {pts[0][0]}"
    for (n0, s0), (n1, s1) in zip(pts, pts[1:]):
        if s0 >= 0.5 > s1:
            half = round(float(np.exp(np.log(n0) + (s0 - 0.5) / (s0 - s1) * (np.log(n1) - np.log(n0)))))
    out["half_recovered_at"] = half if half is not None else (f"over {pts[-1][0]}" if pts else None)

    # 3. do reductions add up? shares fitted on half the designs, tested on the other half
    runs = list(mix)

    def fit(rs: list[str]) -> dict:
        w = {0: 1.0}
        for n in LEVELS:
            rows = [(o["gap"], o["step1"]) for o in own if o["count"] == n and o["run"] in rs and n > 0]
            if rows:
                w[n] = sum(g for g, _ in rows) / sum(e for _, e in rows)
        return w

    pred = {}
    for half_ in (0, 1):
        w = fit([r for r in runs if G.MIX[r]["draw"] % 2 == half_])
        for r in runs:
            if G.MIX[r]["draw"] % 2 != half_ and all(n in w for n in mix[r]["reduced"].values()):
                pred[r] = {c: sum(w[n] * table[k][c] for k, n in mix[r]["reduced"].items()) for c in CATS}
    rows = [{"run": r, "category": c, "observed": mix[r]["cells"][c], "predicted": p[c],
             "kind": "reduced" if c in mix[r]["reduced"] else "full share" if c in D.TRAIN else "never trained"}
            for r, p in pred.items() for c in CATS]
    out["additive_cells"] = rows
    add = {}
    for kind in ("all", "reduced", "full share", "never trained"):
        sel = [x for x in rows if kind in ("all", x["kind"])]
        if len(sel) > 3:
            o, p = np.array([x["observed"] for x in sel]), np.array([x["predicted"] for x in sel])
            slope, icpt = np.polyfit(p, o, 1)
            add[kind] = {"cells": len(sel), "r": float(np.corrcoef(o, p)[0, 1]), "slope": float(slope), "intercept": float(icpt),
                         "mean_observed": float(o.mean()), "mean_predicted": float(p.mean())}
    out["additive"] = add

    # 2. past the floor's amount: cells of categories at their full share, raw and after the prediction above
    fs = [x for x in rows if x["kind"] == "full share"]
    by_run = {}
    for x in fs:
        by_run.setdefault(x["run"], []).append([x["observed"], x["observed"] - x["predicted"]])
    if by_run:
        per_run = np.array([np.mean(v, 0) for v in by_run.values()])       # designs are the resampling unit
        out["full_share"] = {"cells": len(fs), "designs": len(by_run), "gap": boot(per_run[:, 0]), "gap_minus_prediction": boot(per_run[:, 1]),
                             "photos": [min(min(v for v in G.MIX[r]["counts"].values() if v > 800) for r in by_run),
                                        max(max(G.MIX[r]["counts"].values()) for r in by_run)]}
    return out


def reliability() -> dict | None:
    """How well a photo's gap agrees between noise draws and between the two blocks."""
    fa = [photo_score(r, "a") for r in FULL]
    fb = [photo_score(r, "b") for r in FULL]
    if any(v is None for v in fa + fb):
        return None
    cat = np.load(S.scores_dir("a") / "pretrained.npz")["category"]
    floor_a, floor_b = np.mean(fa, 0), np.mean(fb, 0)
    d0 = np.mean([photo_score(r, "a", slice(0, 1)) for r in FULL], 0)
    d1 = np.mean([photo_score(r, "a", slice(1, 2)) for r in FULL], 0)
    def halves(r: str, block: str) -> np.ndarray:
        """[photo, 2 halves]: log loss per hidden half (side half, then top or bottom half)."""
        return np.log(np.load(S.scores_dir(block) / f"{r}.npz")["hidden"]).mean(axis=(2, 3))

    ha, hb = np.mean([halves(r, "a") for r in FULL], 0), np.mean([halves(r, "b") for r in FULL], 0)
    out = {}
    groups = {"step 1 leave-outs, the left-out category": [(r, [c]) for c, r in LEAVE.items()],
              "mixed designs, the reduced categories": [(r, list(d["reduced"])) for r, d in G.MIX.items()]}
    for name, items in groups.items():
        draws, blocks, overlap, opposite = [], [], [], []
        for r, cs in items:
            a, b = photo_score(r, "a"), photo_score(r, "b")
            if a is None or b is None:
                continue
            for c in cs:
                m = cat == c
                blocks.append(np.corrcoef((a - floor_a)[m], (b - floor_b)[m])[0, 1])
                ga, gb = (halves(r, "a") - ha)[m], (halves(r, "b") - hb)[m]
                overlap.append(np.corrcoef(ga[:, 0], ga[:, 1])[0, 1])           # a side half and the top or bottom half share a quarter
                opposite.append(np.mean([np.corrcoef(ga[:, k], gb[:, k])[0, 1] for k in (0, 1)]))   # a half and the opposite half
                draws.append(np.corrcoef((photo_score(r, "a", slice(0, 1)) - d0)[m], (photo_score(r, "a", slice(1, 2)) - d1)[m])[0, 1])
        if blocks:
            rd, rb = float(np.mean(draws)), float(np.mean(blocks))
            out[name] = {"pairs": len(blocks), "between_draws": rd, "block_a": 2 * rd / (1 + rd), "between_blocks": rb, "both_blocks": 2 * rb / (1 + rb),
                         "halves_sharing_a_quarter": float(np.mean(overlap)), "opposite_halves": float(np.mean(opposite))}
    return out


def charts(out: dict, img: Path) -> dict:
    files = {}
    if "curve" not in out:
        return files
    own, curve, table = out["own_cells"], out["curve"], out["step1_table"]
    pos = {n: i for i, n in enumerate(LEVELS)}
    fullpos = len(LEVELS)
    ticks = [str(n) for n in LEVELS] + ["1,500\n(the floor)"]

    # chart 1: the dose curve, pooled
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    axes(ax)
    ax.axhspan(-2 * out["null_sd"], 2 * out["null_sd"], color="#d9d8d2", alpha=0.6, lw=0, label="seed noise of one cell (±2 SD)")
    rng = np.random.default_rng(0)
    ax.scatter([pos[o["count"]] + rng.uniform(-0.13, 0.13) for o in own], [o["gap"] for o in own], s=22, color=GREY, alpha=0.75,
               linewidths=0, label="one design, one reduced category")
    ax.scatter([-0.3] * len(D.TRAIN), [table[c][c] for c in D.TRAIN], s=30, facecolors="none", edgecolors=ORANGE, linewidths=1.4,
               label="step 1 leave-out runs (0 photos)")
    xs = [pos[n] for n in LEVELS if n in curve] + [fullpos]
    ys = [curve[n]["gap"][0] for n in LEVELS if n in curve] + [0.0]
    ax.plot(xs, ys, "-", color=BLUE, lw=2, zorder=3)
    for n in LEVELS:
        if n in curve:
            m, lo, hi = curve[n]["gap"]
            ax.plot([pos[n]] * 2, [lo, hi], color=BLUE, lw=2, zorder=3)
            ax.plot(pos[n], m, "o", color=BLUE, ms=8, mec=SURFACE, mew=2, zorder=4)
            ax.annotate(f"{m:+.2f}", (pos[n], hi), textcoords="offset points", xytext=(10, 2), fontsize=9, color=INK)
    ax.plot(fullpos, 0, "o", color=BLUE, ms=8, mec=SURFACE, mew=2, zorder=4, label="mean over cells, 95% interval")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_xlim(-0.6, fullpos + 0.4)
    ax.set_xlabel("photos of the category in the training set (of 15,000)", color=INK2)
    ax.set_ylabel("gap to the floor on the category's\nown test photos (points)", color=INK2)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(img / "mix_curve.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)
    files["curve"] = "img/mix_curve.png"

    # chart 2: the same per category
    fig, axs = plt.subplots(2, 5, figsize=(13, 5.4), sharex=True, sharey=True)
    for ax, c in zip(axs.ravel(), D.TRAIN):
        axes(ax)
        ax.axhspan(-2 * out["null_sd"], 2 * out["null_sd"], color="#d9d8d2", alpha=0.6, lw=0)
        mine = [o for o in own if o["category"] == c]
        ax.scatter([pos[o["count"]] for o in mine], [o["gap"] for o in mine], s=26, color=BLUE, linewidths=0, zorder=3)
        ax.scatter([-0.3], [table[c][c]], s=30, facecolors="none", edgecolors=ORANGE, linewidths=1.4, zorder=3)
        means = [(pos[n], np.mean([o["gap"] for o in mine if o["count"] == n])) for n in LEVELS if any(o["count"] == n for o in mine)]
        ax.plot([p for p, _ in means] + [fullpos], [v for _, v in means] + [0], color=BLUE, lw=1.5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(c.replace("_", " "), fontsize=10, color=INK, loc="left")
        ax.set_xticks(range(len(ticks)), [str(n) for n in LEVELS] + ["1,500"])
        ax.set_xlim(-0.6, fullpos + 0.4)
    fig.supxlabel("photos of the category in the training set (orange ring: step 1 leave-out run)", color=INK2, fontsize=10)
    fig.supylabel("gap to the floor (points)", color=INK2, fontsize=10)
    fig.tight_layout()
    fig.savefig(img / "mix_curve_by_category.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)
    files["by_category"] = "img/mix_curve_by_category.png"

    # chart 3: observed against the sum of single reductions
    rows = out.get("additive_cells") or []
    if rows:
        fig, ax = plt.subplots(figsize=(6.4, 5.6))
        axes(ax)
        for kind, col in (("full share", GREY), ("never trained", AQUA), ("reduced", BLUE)):
            sel = [x for x in rows if x["kind"] == kind]
            label = {"full share": "a trained category at its full share", "never trained": "a never-trained category",
                     "reduced": "a reduced category"}[kind]
            ax.scatter([x["predicted"] for x in sel], [x["observed"] for x in sel], s=20, color=col, alpha=0.8, linewidths=0, label=label)
        lim = [min(min(x["predicted"], x["observed"]) for x in rows) - 0.02, max(max(x["predicted"], x["observed"]) for x in rows) + 0.02]
        ax.plot(lim, lim, color=INK2, lw=0.8, ls="--")
        ax.set_xlabel("predicted: sum of step 1 effects of the three reduced\ncategories, scaled by the dose curve (points)", color=INK2)
        ax.set_ylabel("observed gap of the cell (points)", color=INK2)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(img / "mix_additive.png", dpi=130, facecolor=SURFACE)
        plt.close(fig)
        files["additive"] = "img/mix_additive.png"
    return files


def sample_sheets(img: Path) -> list[tuple[str, str]]:
    """Per sample photo of a trained category: real, shown, pretrained, a full run, then the mixed designs
    that reduced its category, fewest photos first. Returns (caption, file)."""
    T, PAD, HEAD = 176, 4, 30
    done = []
    for c, pid, _ in S.sample_photos():
        if c not in D.TRAIN:
            continue
        cols = [("real", "_real"), ("shown", "_input"), ("pretrained", "pretrained"), ("floor run", "all_s0")]
        red = sorted(((d["reduced"][c], r) for r, d in G.MIX.items() if c in d["reduced"]))
        cols += [(f"{n} photos", r) for n, r in red]
        cols = [(lab, r) for lab, r in cols if (M.ROOT / "samples" / r / f"{pid}.jpg").exists()]
        if len(cols) < 5:
            continue
        sheet = Image.new("RGB", (len(cols) * (T + PAD) + PAD, T + HEAD + PAD), SURFACE)
        dr = ImageDraw.Draw(sheet)
        for i, (lab, r) in enumerate(cols):
            x = PAD + i * (T + PAD)
            sheet.paste(Image.open(M.ROOT / "samples" / r / f"{pid}.jpg").resize((T, T), Image.LANCZOS), (x, HEAD))
            dr.text((x + 2, 4), lab, fill=INK)
            if not r.startswith(("_", "pretrained", "all")):
                dr.text((x + 2, 16), r, fill=INK2)
        name = f"mix_samples_{c}_{pid.replace('/', '_')[-24:]}.jpg"
        sheet.save(img / name, quality=88)
        done.append((f"{c.replace('_', ' ')} test photo: models with fewer to more {c.replace('_', ' ')} training photos", f"img/{name}"))
    return done


def main():
    rep = M.ROOT / "report"
    img = rep / "img"
    img.mkdir(parents=True, exist_ok=True)
    have_b = all((S.scores_dir("b") / f"{r}.npz").exists() for r in FULL)
    out = analyse("ab" if have_b else "a")
    check = analyse("a") if have_b else None
    rel = reliability()
    summary = {"main": out, "block_a_only": check, "reliability": rel}
    (rep / "mix_summary.json").write_text(json.dumps(summary, indent=1))
    files = charts(out, img)
    sheets = sample_sheets(img)

    def f(t):
        return f"{t[0]:+.3f} <small>[{t[1]:+.3f}, {t[2]:+.3f}]</small>"

    parts = []
    if "curve" in out:
        rows = "".join(
            f"<tr><td>{n:,}</td><td>{v['cells']}</td><td>{f(v['gap'])}</td><td>{100 * v['share'][0]:.0f}% <small>[{100 * v['share'][1]:.0f}, {100 * v['share'][2]:.0f}]</small></td>"
            + (f"<td>{check['curve'][n]['gap'][0]:+.3f}</td>" if check and n in check.get("curve", {}) else "<td></td>") + "</tr>"
            for n, v in out["curve"].items())
        parts.append(f"""<h2>1. Gap against the number of photos</h2><img src="{files['curve']}">
<table><tr><th>photos of the category</th><th>cells</th><th>gap on its own test photos (points)</th><th>share of the step 1 leave-out effect</th><th>gap, block a only</th></tr>{rows}</table>
<p>Step 1's leave-out effect (0 photos, the other nine at 1,667 each) averages {out['step1_mean']:+.3f} points. Half of it is recovered at
<b>{out['half_recovered_at']}</b> photos. Seed noise of one cell: SD {out['null_sd']:.3f} points.</p>
<img src="{files['by_category']}">""")
    if "full_share" in out:
        v = out["full_share"]
        parts.append(f"""<h2>2. More photos than the floor had</h2>
<p>Categories at their full share had {v['photos'][0]:,} to {v['photos'][1]:,} photos, against 1,500 in the floor runs. Their mean gap over
{v['designs']} designs ({v['cells']} cells) is {f(v['gap'])} points. After subtracting what the three reduced categories are predicted to cost them
(section 3) it is {f(v['gap_minus_prediction'])}.</p>""")
    if "additive" in out and out["additive"]:
        rows = "".join(f"<tr><td>{k}</td><td>{v['cells']}</td><td>{v['r']:.2f}</td><td>{v['slope']:.2f}</td><td>{v['mean_observed']:+.3f}</td><td>{v['mean_predicted']:+.3f}</td></tr>"
                       for k, v in out["additive"].items())
        parts.append(f"""<h2>3. Do reductions add up?</h2><img src="{files.get('additive', '')}">
<table><tr><th>cells</th><th>n</th><th>correlation</th><th>slope</th><th>mean observed</th><th>mean predicted</th></tr>{rows}</table>
<p>Predicted: for each of the design's three reduced categories, step 1's effect of leaving it out on the test category, times the share of
that effect remaining at its count; summed. Shares are fitted on the other half of the designs.</p>""")
    if rel:
        rows = "".join(f"<tr><td>{k}</td><td>{v['pairs']}</td><td>{v['between_draws']:.2f}</td><td>{v['block_a']:.2f}</td><td>{v['between_blocks']:.2f}</td><td>{v['both_blocks']:.2f}</td><td>{v['halves_sharing_a_quarter']:.2f}</td><td>{v['opposite_halves']:.2f}</td></tr>"
                       for k, v in rel.items())
        parts.append(f"""<h2>4. How reliable is one photo's gap?</h2>
<table><tr><th>photos</th><th>run × category pairs</th><th>agreement of the 2 draws in block a</th><th>reliability of block a</th><th>agreement of blocks a and b</th><th>reliability of both</th><th>a side half against the top or bottom half</th><th>a half against the opposite half</th></tr>{rows}</table>
<p>Correlations across the category's test photos of one photo's gap. The two draws in block a hide the same halves; blocks a and b hide
different halves. A photo's gap agrees with itself when the same half is hidden and hardly at all when the opposite half is.</p>""")
    pr = M.ROOT / "predictor" / "mix_results.json"
    if pr.exists() and (img / "mix_predictor.png").exists():
        res = json.loads(pr.read_text())
        names = {"dinov2_iter": "DINOv2, iterated", "dinov2": "DINOv2", "clip": "CLIP", "siglip": "SigLIP 2"}
        kinds = {"knn": "change in distance to the 5th nearest training photo", "density": "change in the soft count of nearby training photos"}
        rows = "".join(
            f"<tr><td>{split}</td><td>{names[k.split(' / ')[0]]}</td><td>{kinds[k.split(' / ')[1]]}</td><td>{v['cells']}</td><td>{v['cells_r']:.2f}</td>"
            f"<td>{v['photos_r']:.2f}</td><td>{v['own_photos_r']:.2f}</td></tr>" for split, d in res["results"].items() for k, v in d.items())
        parts.append(f"""<h2>5. Predicting the gaps from embeddings alone</h2>
<p>No category labels and no proxy run of the design: only the embeddings of the test photo, of the design's training photos and of the
floor's training photos (<code>mix_predictor.py</code>, {res['mixed_designs']} mixed designs). The chart is the iterated DINOv2 soft count,
fitted on step 1's leave-out runs and applied to the mixed designs.</p><img src="img/mix_predictor.png">
<table><tr><th>fitted on, tested on</th><th>embedding</th><th>predictor</th><th>cells</th><th>correlation over cells</th><th>over photos</th>
<th>over photos of the reduced categories</th></tr>{rows}</table>""")
    samp = "".join(f"<p><small>{html.escape(cap)}</small><br><img src='{file}'></p>" for cap, file in sheets)
    cols = ["_real", "_input", "pretrained", "all_s0"] + [r for r in G.MIX if (M.ROOT / "samples" / r).exists()]
    head = "".join(f"<th>{html.escape({'_real': 'real', '_input': 'shown'}.get(c, c))}"
                   + (f"<br><small>{', '.join(f'{k} {v}' for k, v in G.MIX[c]['reduced'].items())}</small>" if c in G.MIX else "") + "</th>" for c in cols)
    grid = "".join("<tr>" + "".join(
        f"<td><img loading=lazy src='samples/{c}/{pid}.jpg'></td>" if (M.ROOT / 'samples' / c / f'{pid}.jpg').exists() else "<td></td>"
        for c in cols) + f"<td style='text-align:left'><small>{cat_}</small></td></tr>" for cat_, pid, _ in S.sample_photos())
    n_mix = len(out.get("mix", {}))
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Image proxy: step 1b</title><style>{CSS}</style></head><body>
<h1>Image proxy, step 1b: how much of a category a training set needs</h1>
<p>30 fine-tunes on 15,000 real Places365 photos each. Every design reduces three of the ten room categories to 0, 50, 200 or 800 photos and
shares the rest among the other seven. A cell's gap is its loss on the hidden half against the full runs of step 1 (the floor), in points
(0.01 log loss). Scores use {'both scoring blocks (four halves per photo, 4 noise draws)' if have_b else 'block a only so far (two halves per photo, 2 draws)'}.</p>
{f"<p><b>Not scored yet:</b> {', '.join(out['missing'])}.</p>" if out.get('missing') else ''}
<div class=stats><div class=stat><b>{n_mix} of {len(G.MIX)}</b>mixed designs scored</div>
{f"<div class=stat><b>{out['half_recovered_at']}</b>photos recover half the leave-out effect</div>" if out.get('half_recovered_at') else ''}
<div class=stat><b>{out['null_sd']:.3f}</b>seed noise of a cell (points)</div></div>
{''.join(parts)}
<h2>Inpainting attempts</h2>
<p>The same test photo and noise for every model. The visible half is the photo's own.</p>
{samp}
<h3>Every mixed design</h3>
<div class=scroll><table class=samples><tr>{head}<th></th></tr>{grid}</table></div>
</body></html>"""
    (rep / "mix.html").write_text(page)
    print(rep / "mix.html", "| mixed designs scored:", n_mix, "| blocks:", out["blocks"], "| missing:", len(out.get("missing", [])))


if __name__ == "__main__":
    main()
