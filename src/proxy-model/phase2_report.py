"""Phase 2 report: how each fine-tune changed the proxy's loss on the reference clips.

Reads:
- phase 1's zero-shot scores (the baseline);
- phase2/scores/<run>_clips.jsonl from score_clips.py --lora, with the same clips, noise levels and
  noise draws.

Everything is a change from the baseline, per clip, in log loss: -0.05 is about 5% lower loss.

**Change per clip:**
- hidden: the change on regions the input frame doesn't show, which is what new content teaches;
- visible: the change on regions it shows (copying and texture);
- excess: hidden minus visible.

**Reliability of a change:**
- each draw gives its own change (fine-tuned minus baseline on the same noise);
- the two draws' changes are correlated across clips within a source (Spearman);
- Spearman-Brown corrects that to both draws.

**Intervals:** 95% bootstrap over scenes, since clips of one scene aren't independent.

**Prediction, fixed before any corpus scores existed (COVERED):** the dream-ssl corpus has bedrooms,
living rooms, home and startup offices, a diner, dining rooms, hotel lobbies, art studios and game
rooms. Reference groups with a counterpart are "covered"; groups clearly outside the corpus are
"not covered". The prediction is that the corpus fine-tune lowers hidden loss more on covered groups
than on uncovered ones, and more so than the real control does. The control's training scenes are
DL3DV, so it should help DL3DV most.

.venv/bin/python src/proxy-model/phase2_report.py [--samples]
Out: phase2/report/index.html, summary.json, img/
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
from phase1_report import CSS, GRID, HIDDEN_RGB, INK, INK2, SRC, SURFACE, style  # noqa: E402
from score_clips import load_scores  # noqa: E402

ROOT = Path("/mnt/data/nathan.reilly/proxy-model")
BASE = ROOT / "phase1" / "zero_shot_clips.jsonl"
P2 = ROOT / "phase2"
CLIPS = ROOT / "clips_poc"
DESIGNS = {"dl3dv": ("Real control (DL3DV)", "#2f9e6b"), "dreamssl": ("dream-ssl corpus", "#c2418f")}
STEPS = (1000, 2000)
LEVELS = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9]

# Fixed on 2026-11-09, before any dream-ssl fine-tune was scored.
COVERED = {
    "scannetpp": {"covered": {"bedroom", "living_room", "office"},
                  "not": {"bathroom", "kitchen", "storage", "hallway", "classroom"}},
    "dl3dv": {"covered": {"Hotels and Accommodations", "Restaurants and Cafes"},
              "not": {"Nature & Outdoors", "Parks and Recreation", "Automotive Services", "Transportation Hubs"}},
}


def per_clip(r, draws, level=None):
    """Mean log loss over latent frames k >= 2 (hidden, visible), over the draws and all levels or one."""
    h, v = [], []
    for x in r["latents"]:
        if x["k"] < 2 or x["hidden"] is None or x["visible"] is None:
            continue
        H, V = np.log(np.array(x["hidden"]))[draws], np.log(np.array(x["visible"]))[draws]
        if level is not None:
            H, V = H[:, level], V[:, level]
        h.append(H.mean())
        v.append(V.mean())
    if not h:
        return None
    return np.array([np.mean(h), np.mean(v), np.mean(h) - np.mean(v)])


def deltas(base: dict, run: dict, draws, level=None) -> dict:
    out = {}
    for cid, r in run.items():
        a, b = per_clip(base[cid], draws, level), per_clip(r, draws, level)
        if a is not None and b is not None:
            out[cid] = b - a
    return out


def boot(vals: np.ndarray, scenes: list, n=2000, seed=0):
    """Mean and 95% interval, resampling scenes."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for v, s in zip(vals, scenes):
        by[s].append(v)
    groups = [np.array(g) for g in by.values()]
    sums = np.array([g.sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    idx = rng.integers(0, len(groups), (n, len(groups)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pct(x):
    return 100 * (np.exp(x) - 1)


def load_runs():
    base = {json.loads(l)["clip"]: json.loads(l) for l in open(BASE)}
    runs = {}
    for d in DESIGNS:
        for s in STEPS:
            rows = load_scores(P2 / "scores", f"{d}_s{s}")
            if len(rows) == len(base):
                runs[(d, s)] = rows
    return base, runs


def reliability(base, run):
    d0, d1 = deltas(base, run, [0]), deltas(base, run, [1])
    out = {}
    for s in SRC:
        ids = [c for c in d0 if base[c]["source"] == s and c in d1]
        out[s] = {}
        for j, nm in enumerate(("hidden", "visible", "excess")):
            rho = spearmanr([d0[c][j] for c in ids], [d1[c][j] for c in ids])[0]
            out[s][nm] = round(float(2 * rho / (1 + rho)), 3)
    return out


def summarise(base, runs):
    S = {}
    for key, run in runs.items():
        d = deltas(base, run, [0, 1])
        rec = {"reliability": reliability(base, run), "source": {}, "group": {}, "covered": {}}
        for s in SRC:
            ids = [c for c in d if base[c]["source"] == s]
            sc = [base[c]["scene"] for c in ids]
            rec["source"][s] = {nm: boot(np.array([d[c][j] for c in ids]), sc) for j, nm in enumerate(("hidden", "visible", "excess"))}
            groups = sorted({base[c]["group"] for c in ids})
            for g in groups:
                gi = [c for c in ids if base[c]["group"] == g]
                rec["group"][f"{s}|{g}"] = {"n": len(gi), "hidden": boot(np.array([d[c][0] for c in gi]), [base[c]["scene"] for c in gi]),
                                           "excess": boot(np.array([d[c][2] for c in gi]), [base[c]["scene"] for c in gi])}
        rec["covered"] = {nm: covered_contrast({c: v[j] for c, v in d.items()}, base) for j, nm in ((0, "hidden"), (2, "excess"))}
        rec["levels"] = {s: {nm: [float(np.mean([v[j] for c, v in deltas(base, run, [0, 1], lv).items() if base[c]["source"] == s]))
                                  for lv in range(len(LEVELS))] for j, nm in enumerate(("hidden", "visible"))} for s in SRC}
        S[key] = rec
    # corpus minus control, clip by clip at the same step: what is specific to the corpus
    for s_ in STEPS:
        if ("dreamssl", s_) in runs and ("dl3dv", s_) in runs:
            dd, dc = deltas(base, runs[("dreamssl", s_)], [0, 1]), deltas(base, runs[("dl3dv", s_)], [0, 1])
            diff = {c: dd[c] - dc[c] for c in dd if c in dc}
            S[("did", s_)] = {"covered": {nm: covered_contrast({c: v[j] for c, v in diff.items()}, base)
                                          for j, nm in ((0, "hidden"), (2, "excess"))}}
    return S


def covered_contrast(vals: dict, base: dict, n_boot: int = 2000, seed: int = 1) -> dict:
    """Covered minus not-covered mean change, within each source, and pooled across sources.

    Each source's difference compares groups of that source only, so the gap between ScanNet++ and DL3DV
    (capture, domain, the control's in-domain advantage) cannot enter it. The pooled estimate weights each
    source's difference by its effective size, 1 / (1/n_covered + 1/n_not). Intervals resample scenes
    within each source and category."""
    rng = np.random.default_rng(seed)
    out, parts = {}, {}
    for s in SRC:
        cells = {}
        for cat in ("covered", "not"):
            by = defaultdict(list)
            for c, v in vals.items():
                if base[c]["source"] == s and base[c]["group"] in COVERED[s][cat]:
                    by[base[c]["scene"]].append(v)
            cells[cat] = [np.array(g) for g in by.values()]
        if not cells["covered"] or not cells["not"]:
            continue
        mc = np.concatenate(cells["covered"]).mean()
        mn = np.concatenate(cells["not"]).mean()
        nc, nn = sum(map(len, cells["covered"])), sum(map(len, cells["not"]))
        out[s] = {"covered": float(mc), "not": float(mn), "diff": float(mc - mn), "n_covered": nc, "n_not": nn}
        parts[s] = (cells, 1 / (1 / nc + 1 / nn))
    boots = {s: [] for s in parts}
    for _ in range(n_boot):
        for s, (cells, _) in parts.items():
            m = {}
            for cat, gs in cells.items():
                pick = rng.integers(0, len(gs), len(gs))
                m[cat] = np.concatenate([gs[k] for k in pick]).mean()
            boots[s].append(m["covered"] - m["not"])
    for s in parts:
        out[s]["lo"], out[s]["hi"] = (float(np.percentile(boots[s], q)) for q in (2.5, 97.5))
    if parts:
        w = np.array([parts[s][1] for s in parts])
        w = w / w.sum()
        pooled = sum(wi * out[s]["diff"] for wi, s in zip(w, parts))
        pb = sum(wi * np.array(boots[s]) for wi, s in zip(w, parts))
        out["pooled"] = {"diff": float(pooled), "lo": float(np.percentile(pb, 2.5)), "hi": float(np.percentile(pb, 97.5)),
                         "weights": {s: round(float(wi), 3) for wi, s in zip(w, parts)}}
    return out


def charts(base, runs, S, img: Path) -> dict:
    files = {}
    # 1. val curves
    fig, axes = plt.subplots(1, len(DESIGNS), figsize=(11, 3.6), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, (dname, (label, _)) in zip(np.atleast_1d(axes), DESIGNS.items()):
        style(ax)
        p = P2 / dname / "val.jsonl"
        v = [json.loads(l) for l in open(p)] if p.exists() else []
        if v:
            steps = [x["step"] for x in v]
            L = np.array([x["loss"] for x in v])
            for i, lv in enumerate(LEVELS):
                ax.plot(steps, 100 * (L[:, i] / L[0, i] - 1), color=cmap(i / (len(LEVELS) - 1)), lw=1.6, label=f"σ {lv}")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{label}: its own held-out scenes", fontsize=10, color=INK)
        ax.set_xlabel("training step", color=INK2)
    np.atleast_1d(axes)[0].set_ylabel("val loss change (%)", color=INK2)
    np.atleast_1d(axes)[-1].legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(img / "val.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)
    files["val"] = "img/val.png"

    # 2. reference change by source and region, per run
    fig, ax = plt.subplots(figsize=(11, 3.8))
    style(ax)
    cats = [(s, nm) for s in SRC for nm in ("hidden", "visible")]
    keys = sorted(runs, key=lambda k: (list(DESIGNS).index(k[0]), k[1]))
    w = 0.8 / max(1, len(keys))
    for i, k in enumerate(keys):
        col = DESIGNS[k[0]][1]
        for j, (s, nm) in enumerate(cats):
            m, lo, hi = (pct(np.array(S[k]["source"][s][nm]))).tolist()
            x = j + (i - (len(keys) - 1) / 2) * w
            ax.bar(x, m, w * 0.9, color=col, alpha=0.45 if k[1] != max(STEPS) else 0.95,
                   label=f"{DESIGNS[k[0]][0]}, step {k[1]}" if j == 0 else None)
            ax.plot([x, x], [lo, hi], color=INK, lw=1)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(cats)), [f"{SRC[s][0]}\n{nm} regions" for s, nm in cats])
    ax.set_ylabel("loss change vs zero-shot (%)", color=INK2)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(img / "sources.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)
    files["sources"] = "img/sources.png"

    # 3. per-group hidden change, final step
    finals = [k for k in keys if k[1] == max(STEPS)]
    if finals:
        groups = sorted({g for k in finals for g in S[k]["group"]},
                        key=lambda g: (list(SRC).index(g.split("|")[0]), -base_groupsize(base, g)))
        fig, ax = plt.subplots(figsize=(10, 0.32 * len(groups) + 1.2))
        style(ax)
        for i, k in enumerate(finals):
            for y, g in enumerate(groups):
                if g not in S[k]["group"]:
                    continue
                m, lo, hi = pct(np.array(S[k]["group"][g]["hidden"]))
                yy = y + (i - (len(finals) - 1) / 2) * 0.28
                ax.plot([lo, hi], [yy, yy], color=DESIGNS[k[0]][1], lw=1.2, alpha=0.7)
                ax.plot(m, yy, "o", color=DESIGNS[k[0]][1], ms=5, label=DESIGNS[k[0]][0] if y == 0 else None)
        labels = []
        for g in groups:
            s, name = g.split("|")
            tag = " ●" if name in COVERED[s]["covered"] else (" ○" if name in COVERED[s]["not"] else "")
            labels.append(f"{SRC[s][0].split()[0]} · {name} (n={S[finals[0]]['group'].get(g, {}).get('n', 0)}){tag}")
        ax.set_yticks(range(len(groups)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel("hidden-region loss change vs zero-shot (%) · ● covered by the corpus, ○ not (fixed in advance)", color=INK2)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(img / "groups.png", dpi=130, facecolor=SURFACE)
        plt.close(fig)
        files["groups"] = "img/groups.png"

    # 4. change by noise level
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, s in zip(axes, SRC):
        style(ax)
        for k in finals:
            for nm, ls in (("hidden", "-"), ("visible", "--")):
                ax.plot(LEVELS, pct(np.array(S[k]["levels"][s][nm])), ls, color=DESIGNS[k[0]][1], lw=1.6,
                        label=f"{DESIGNS[k[0]][0]}, {nm}")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(SRC[s][0], fontsize=10, color=INK)
        ax.set_xlabel("noise level σ", color=INK2)
    axes[0].set_ylabel("loss change vs zero-shot (%)", color=INK2)
    axes[-1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(img / "levels.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)
    files["levels"] = "img/levels.png"

    # 5. per-clip excess change, corpus vs control
    kc, kd = ("dl3dv", max(STEPS)), ("dreamssl", max(STEPS))
    if kc in runs and kd in runs:
        dc, dd = deltas(base, runs[kc], [0, 1]), deltas(base, runs[kd], [0, 1])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, s in zip(axes, SRC):
            style(ax)
            ids = [c for c in dc if c in dd and base[c]["source"] == s]
            x, y = pct(np.array([dc[c][0] for c in ids])), pct(np.array([dd[c][0] for c in ids]))
            ax.scatter(x, y, s=8, color=SRC[s][1], alpha=0.6)
            lim = [min(x.min(), y.min()), max(x.max(), y.max())]
            ax.plot(lim, lim, color=INK2, lw=0.8)
            ax.set_title(f"{SRC[s][0]}: ρ = {spearmanr(x, y)[0]:.2f}", fontsize=10, color=INK)
            ax.set_xlabel("control: hidden loss change (%)", color=INK2)
            ax.set_ylabel("corpus: hidden loss change (%)", color=INK2)
        fig.tight_layout()
        fig.savefig(img / "scatter.png", dpi=130, facecolor=SURFACE)
        plt.close(fig)
        files["scatter"] = "img/scatter.png"
    return files


def base_groupsize(base, g):
    s, name = g.split("|")
    return sum(1 for r in base.values() if r["source"] == s and r["group"] == name)


def samples(base, img: Path, picks: list[str]) -> str:
    """Generated video along the same real clips: zero-shot, control and corpus fine-tunes, one seed."""
    import torch
    import proxy_wan as P
    import train_lora as T
    from score_clips import load_clip
    proxy = P.WanProxy()
    loras = {d: P2 / d / f"lora_step{max(STEPS)}.pt" for d in DESIGNS if (P2 / d / f"lora_step{max(STEPS)}.pt").exists()}
    gens = {c: {} for c in picks}
    clips = {c: load_clip(CLIPS / c) for c in picks}
    for c in picks:
        m, frames, masks, K, rels = clips[c]
        gens[c]["zero-shot"] = proxy.sample(frames[0], K, rels, seed=0)
    cfgs = {}
    for d, path in loras.items():
        cfgs[d] = json.loads((path.parent / "config.json").read_text())
        T.load_lora(proxy.transformer, path, cfgs[d]["rank"], cfgs[d]["alpha"])
        for c in picks:
            m, frames, masks, K, rels = clips[c]
            gens[c][DESIGNS[d][0]] = proxy.sample(frames[0], K, rels, seed=0)
        del proxy                                           # reload a clean base for the next LoRA
        torch.cuda.empty_cache()
        proxy = P.WanProxy()
    parts = []
    for c in picks:
        m, frames, masks, K, rels = clips[c]
        tag = c.replace("/", "_")
        cols = list(gens[c]) + ["real", "real, hidden in red"]
        rows_html = []
        for f in (8, 16, 24, 32):
            tinted = frames[f].astype(float)
            mk = masks[f - 1]
            tinted[mk == 0] = 0.55 * tinted[mk == 0] + 0.45 * HIDDEN_RGB
            ims = [gens[c][k][f] for k in gens[c]] + [frames[f], tinted.astype(np.uint8)]
            cells = []
            for j, im in enumerate(ims):
                Image.fromarray(im).resize((270, 180), Image.LANCZOS).save(img / f"s_{tag}_{j}_{f}.jpg", quality=86)
                cells.append(f"<td><img src='img/s_{tag}_{j}_{f}.jpg'></td>")
            rows_html.append(f"<tr><td>frame {f}<br>turn {m['turn_deg'][f]:.0f}°<br>{m['hidden_share'][f - 1]:.0%} hidden</td>{''.join(cells)}</tr>")
        strip = [Image.fromarray(np.concatenate([gens[c][k][i] for k in gens[c]] + [frames[i]], 1)) for i in range(len(frames))]
        strip = [s.resize((s.width // 3, s.height // 3)) for s in strip]
        strip[0].save(img / f"s_{tag}.gif", save_all=True, append_images=strip[1:], duration=100, loop=0)
        Image.fromarray(frames[0]).resize((360, 240), Image.LANCZOS).save(img / f"s_{tag}_in.jpg", quality=88)
        r = base[c]
        parts.append(f"""<h3>{SRC[r['source']][0]} · {html.escape(r['group'])} · <code>{html.escape(c)}</code></h3>
<div class=row><div><img src='img/s_{tag}_in.jpg'><p>Input frame.</p></div><div><img src='img/s_{tag}.gif'>
<p>Left to right: {', '.join(html.escape(k) for k in gens[c])}, real.</p></div></div>
<table><tr><th></th>{''.join(f'<th>{html.escape(k)}</th>' for k in cols)}</tr>{''.join(rows_html)}</table>""")
        print("sample", c, flush=True)
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="*", default=None, help="clip ids to generate along (none given: two defaults)")
    a = ap.parse_args()
    base, runs = load_runs()
    rep = P2 / "report"
    img = rep / "img"
    img.mkdir(parents=True, exist_ok=True)
    S = summarise(base, runs)
    files = charts(base, runs, S, img)
    samp = ""
    if a.samples is not None:
        picks = a.samples or [next(c for c in sorted(base) if base[c]["source"] == "scannetpp" and base[c]["group"] == "living_room"),
                              next(c for c in sorted(base) if base[c]["source"] == "dl3dv" and base[c]["group"] == "Hotels and Accommodations")]
        samp = samples(base, img, picks)
        (rep / "samples_fragment.html").write_text(samp)
    elif (rep / "samples_fragment.html").exists():        # keep the last generated samples
        samp = (rep / "samples_fragment.html").read_text()
    (rep / "summary.json").write_text(json.dumps({f"{k[0]}_s{k[1]}": v for k, v in S.items()}, indent=1, default=float))

    def fmt(t):
        m, lo, hi = pct(np.array(t))
        return f"{m:+.1f}% <small>[{lo:+.1f}, {hi:+.1f}]</small>"

    keys = sorted((k for k in S if k[0] in DESIGNS), key=lambda k: (list(DESIGNS).index(k[0]), k[1]))
    src_rows = "".join(f"<tr><td>{DESIGNS[k[0]][0]}, step {k[1]}</td>" + "".join(
        f"<td>{fmt(S[k]['source'][s][nm])}</td>" for s in SRC for nm in ("hidden", "visible", "excess")) + "</tr>" for k in keys)
    rel_rows = "".join(f"<tr><td>{DESIGNS[k[0]][0]}, step {k[1]}</td>" + "".join(
        f"<td>{S[k]['reliability'][s][nm]:.2f}</td>" for s in SRC for nm in ("hidden", "visible", "excess")) + "</tr>" for k in keys)

    def ci(x):
        return f"{100 * x['diff']:+.1f} <small>[{100 * x['lo']:+.1f}, {100 * x['hi']:+.1f}]</small>"

    def cov_table(score: str) -> str:
        rows = []
        for k in keys + sorted(k for k in S if k[0] == "did"):
            label = (f"{DESIGNS[k[0]][0]}, step {k[1]}" if k[0] in DESIGNS else f"<b>corpus minus control</b>, step {k[1]}")
            c = S[k]["covered"][score]
            cells = "".join(f"<td>{pct(c[s]['covered']):+.1f}% / {pct(c[s]['not']):+.1f}%</td><td>{ci(c[s])}</td>"
                            if s in c else "<td>–</td><td>–</td>" for s in SRC)
            rows.append(f"<tr><td>{label}</td>{cells}<td><b>{ci(c['pooled'])}</b></td></tr>" if "pooled" in c else "")
        return (f"<table><tr><th>{score} regions</th>" + "".join(f"<th>{SRC[s][0]}: covered / not</th><th>difference</th>" for s in SRC)
                + "<th>pooled, source held fixed</th></tr>" + "".join(rows) + "</table>")

    cov_def = "".join(f"<li><b>{SRC[s][0]}</b>: covered = {', '.join(sorted(COVERED[s]['covered']))}; not covered = "
                      f"{', '.join(sorted(COVERED[s]['not']))}</li>" for s in SRC)
    head = "".join(f"<th>{SRC[s][0]} {nm}</th>" for s in SRC for nm in ("hidden", "visible", "excess"))
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Phase 2: fine-tunes</title><style>{CSS}</style></head><body>
<h1>Phase 2: what fine-tuning the proxy changes on the reference</h1>
<p>Two LoRA fine-tunes of the proxy at the same budget (2,000 steps × 4 clips):</p>
<ul><li>on the <b>dream-ssl corpus</b>, rendered as camera paths;</li>
<li>on a <b>real control</b>: DL3DV scenes outside the reference.</li></ul>
<p>Each checkpoint is rescored on the 792 reference clips with phase 1's noise, and compared clip by clip with the zero-shot
score. Negative means the fine-tune predicts that region better than the pretrained proxy did.</p>
<h2>The training data</h2><img src="img/corpus_paths.jpg">
<p>One corpus scene per room type: four frames of a 360° rotation, then three of a walk. Two rotations and a walk per scene,
135 scenes; 9 held out for validation.</p>
<h2>Did training work?</h2><img src="{files['val']}">
<p>Each design's own held-out scenes, relative to step 0.</p>
<h2>Change on the reference</h2><img src="{files['sources']}">
<table><tr><th>run</th>{head}</tr>{src_rows}</table>
<p>Mean change, with a 95% interval from resampling scenes.</p>
<h2>Is a per-clip change reliable?</h2>
<p>Each noise draw gives its own change per clip. These are the draws' agreement across clips (Spearman-Brown, both draws).</p>
<table><tr><th>run</th>{head}</tr>{rel_rows}</table>
<h2>Where the corpus helps: the prediction</h2>
<p>Fixed in code before the corpus fine-tune was scored:</p><ul>{cov_def}</ul>
{cov_table("hidden")}
<p>Differences are in log loss × 100, roughly percentage points. Negative means the loss fell more on covered groups than on
uncovered groups <i>of the same source</i>. No comparison crosses sources, so the ScanNet++/DL3DV gap, including the control's
in-domain advantage on DL3DV, can't enter. "Pooled" combines the two within-source differences, weighting each by its size.
"Corpus minus control" first subtracts the control's change from the corpus's on every clip. That removes what any fine-tune does
to these clips (format adaptation, indoor homes in general), leaving what is specific to the corpus.</p>
<details><summary>The same on excess (hidden minus visible)</summary>{cov_table("excess")}</details>
{f'<img src="{files["groups"]}">' if 'groups' in files else ''}
<h2>By noise level</h2><img src="{files['levels']}">
{f'<h2>Do the two fine-tunes move the same clips?</h2><img src="{files["scatter"]}">' if 'scatter' in files else ''}
{'<h2>Generated along real clips</h2>' + samp if samp else ''}
</body></html>"""
    (rep / "index.html").write_text(page)
    print(rep / "index.html")


if __name__ == "__main__":
    main()
