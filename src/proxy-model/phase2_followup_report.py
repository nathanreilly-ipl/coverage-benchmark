"""Phase 2 follow-up report: what the corpus fine-tune's gain comes from.

Four fine-tunes on the dream-ssl corpus, each compared with the pilot's full-corpus run (`dreamssl`), all
scored at step 2,000 on the same reference clips with the same noise:

- `dreamssl_rot`: only the turn-in-place clips. `dreamssl_walk`: only the walking clips.
  If the pilot's ScanNet++ gain is camera motion, the rotations-only run keeps it and the walks-only
  run loses it.
- `dreamssl_no_bed_living`: the corpus without bedrooms and living rooms. Same motion mix and render
  style as the full corpus, so only content differs.
- `dreamssl_seed1`: the full corpus again with another seed. Its difference from the full run is what
  two runs of one design differ by, the noise floor for every comparison of two runs.

**Leave-out test, fixed here before any of these runs was scored (LEFT_OUT, COMPARISON):** per reference
clip, take the leave-out run's change minus the full run's change on hidden regions. A positive value
means the clip lost gain when the rooms were left out. The test is the mean over ScanNet++ bedroom and
living-room clips minus the mean over the other ScanNet++ room types. Apartments contain both kinds of
room and are reported separately. The same contrast on the seed replicate minus the full run is the
null: it should be about zero.

.venv/bin/python src/proxy-model/phase2_followup_report.py
Out: phase2/report/followup.html, followup.json, img/followup_*.png
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from phase1_report import CSS, INK, INK2, SRC, SURFACE, style  # noqa: E402
from phase2_report import BASE, P2, boot, deltas, pct  # noqa: E402
from score_clips import load_scores  # noqa: E402

STEP = 2000
RUNS = {  # name -> (label, colour)
    "dl3dv": ("Real control (DL3DV)", "#2f9e6b"),
    "dreamssl": ("Corpus, full (seed 0)", "#c2418f"),
    "dreamssl_seed1": ("Corpus, full (seed 1)", "#e39ac6"),
    "dreamssl_rot": ("Corpus, rotations only", "#2a78d6"),
    "dreamssl_walk": ("Corpus, walks only", "#eb6834"),
    "dreamssl_no_bed_living": ("Corpus, no bedrooms or living rooms", "#7a5cc7"),
}
FULL = "dreamssl"
# Fixed on 2026-11-16, before any follow-up run was scored.
LEFT_OUT = {"bedroom", "living_room"}                      # ScanNet++ groups matching the rooms left out
COMPARISON = {"bathroom", "kitchen", "storage", "hallway", "classroom", "office", "conference_room"}
AMBIGUOUS = {"apartment"}                                   # holds both kinds of room: reported apart
REGIONS = ("hidden", "visible")


def contrast(diff: dict, base: dict, n_boot: int = 2000, seed: int = 2) -> dict:
    """Mean of diff over ScanNet++ LEFT_OUT clips minus its mean over COMPARISON clips, with a 95%
    interval from resampling scenes within each side."""
    rng = np.random.default_rng(seed)
    sides = {}
    for name, groups in (("left_out", LEFT_OUT), ("comparison", COMPARISON)):
        by = defaultdict(list)
        for c, v in diff.items():
            if base[c]["source"] == "scannetpp" and base[c]["group"] in groups:
                by[base[c]["scene"]].append(v)
        sides[name] = [np.array(g) for g in by.values()]
    means = {k: float(np.concatenate(v).mean()) for k, v in sides.items()}
    boots = []
    for _ in range(n_boot):
        m = {k: np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for k, g in sides.items()}
        boots.append(m["left_out"] - m["comparison"])
    return {**means, "diff": means["left_out"] - means["comparison"], "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "n_left_out": int(sum(map(len, sides["left_out"]))),
            "n_comparison": int(sum(map(len, sides["comparison"])))}


def main():
    base = {json.loads(l)["clip"]: json.loads(l) for l in open(BASE)}
    scores = {r: load_scores(P2 / "scores", f"{r}_s{STEP}") for r in RUNS}
    scores = {r: s for r, s in scores.items() if len(s) == len(base)}
    missing = [r for r in RUNS if r not in scores]
    D = {r: deltas(base, s, [0, 1]) for r, s in scores.items()}          # clip -> (hidden, visible, excess)
    rep = P2 / "report"
    img = rep / "img"
    img.mkdir(parents=True, exist_ok=True)
    out = {"missing": missing, "runs": {}, "vs_full": {}}

    # 1. change against zero-shot, per source and region
    for r, d in D.items():
        out["runs"][r] = {s: {nm: boot(np.array([d[c][j] for c in d if base[c]["source"] == s]),
                                       [base[c]["scene"] for c in d if base[c]["source"] == s])
                              for j, nm in enumerate(REGIONS)} for s in SRC}

    # 2. each corpus run against the full run, clip by clip
    if FULL in D:
        for r, d in D.items():
            if r in (FULL, "dl3dv"):
                continue
            diff = {c: d[c] - D[FULL][c] for c in d}
            rec = {"source": {}, "groups": {}}
            for s in SRC:
                ids = [c for c in diff if base[c]["source"] == s]
                sc = [base[c]["scene"] for c in ids]
                rec["source"][s] = {nm: {"mean": boot(np.array([diff[c][j] for c in ids]), sc),
                                         "sd": float(np.std([diff[c][j] for c in ids])),
                                         "rho": float(spearmanr([d[c][j] for c in ids], [D[FULL][c][j] for c in ids])[0])}
                                    for j, nm in enumerate(REGIONS)}
            for g in sorted({base[c]["group"] for c in diff if base[c]["source"] == "scannetpp"}):
                ids = [c for c in diff if base[c]["source"] == "scannetpp" and base[c]["group"] == g]
                rec["groups"][g] = {"n": len(ids), "hidden": boot(np.array([diff[c][0] for c in ids]), [base[c]["scene"] for c in ids])}
            rec["contrast"] = {nm: contrast({c: v[j] for c, v in diff.items()}, base) for j, nm in enumerate(REGIONS)}
            out["vs_full"][r] = rec
    (rep / "followup.json").write_text(json.dumps(out, indent=1, default=float))

    # chart 1: runs x (source, region)
    cats = [(s, nm) for s in SRC for nm in REGIONS]
    names = [r for r in RUNS if r in D]
    fig, ax = plt.subplots(figsize=(12, 4))
    style(ax)
    w = 0.84 / max(1, len(names))
    for i, r in enumerate(names):
        for j, (s, nm) in enumerate(cats):
            m, lo, hi = pct(np.array(out["runs"][r][s][nm]))
            x = j + (i - (len(names) - 1) / 2) * w
            ax.bar(x, m, w * 0.92, color=RUNS[r][1], label=RUNS[r][0] if j == 0 else None)
            ax.plot([x, x], [lo, hi], color=INK, lw=0.9)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(cats)), [f"{SRC[s][0]}\n{'unseen' if nm == 'hidden' else 'seen'} regions" for s, nm in cats])
    ax.set_ylabel("loss change vs pretrained (%)", color=INK2)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(img / "followup_runs.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # chart 2: per ScanNet++ room type, leave-out minus full and seed-1 minus full (hidden)
    show = [r for r in ("dreamssl_no_bed_living", "dreamssl_seed1") if r in out["vs_full"]]
    if show:
        groups = sorted(out["vs_full"][show[0]]["groups"], key=lambda g: (g not in LEFT_OUT, g in COMPARISON, g))
        fig, ax = plt.subplots(figsize=(9, 0.42 * len(groups) + 1.4))
        style(ax)
        for i, r in enumerate(show):
            for y, g in enumerate(groups):
                m, lo, hi = pct(np.array(out["vs_full"][r]["groups"][g]["hidden"]))
                yy = y + (i - (len(show) - 1) / 2) * 0.3
                ax.plot([lo, hi], [yy, yy], color=RUNS[r][1], lw=1.4)
                ax.plot(m, yy, "o", color=RUNS[r][1], ms=5, label=f"{RUNS[r][0]} minus full" if y == 0 else None)
        tag = lambda g: " ● left out" if g in LEFT_OUT else (" (both kinds)" if g in AMBIGUOUS else "")  # noqa: E731
        ax.set_yticks(range(len(groups)), [f"{g} (n={out['vs_full'][show[0]]['groups'][g]['n']}){tag(g)}" for g in groups], fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel("ScanNet++ unseen-region loss, run minus full-corpus run (%); positive = lost gain", color=INK2)
        ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        fig.tight_layout()
        fig.savefig(img / "followup_leaveout.png", dpi=130, facecolor=SURFACE)
        plt.close(fig)

    def cell(t):
        m, lo, hi = pct(np.array(t))
        return f"{m:+.1f}% <small>[{lo:+.1f}, {hi:+.1f}]</small>"

    head = "".join(f"<th>{SRC[s][0]} {'unseen' if nm == 'hidden' else 'seen'}</th>" for s, nm in cats)
    rows1 = "".join(f"<tr><td>{RUNS[r][0]}</td>" + "".join(f"<td>{cell(out['runs'][r][s][nm])}</td>" for s, nm in cats) + "</tr>" for r in names)
    rows2 = "".join(f"<tr><td>{RUNS[r][0]} minus full</td>" + "".join(
        f"<td>{cell(v['source'][s][nm]['mean'])}<br><small>per-clip SD {100 * v['source'][s][nm]['sd']:.1f}, ρ {v['source'][s][nm]['rho']:.2f}</small></td>"
        for s, nm in cats) + "</tr>" for r, v in out["vs_full"].items())
    rows3 = "".join(
        f"<tr><td>{RUNS[r][0]} minus full</td><td>{pct(v['contrast']['hidden']['left_out']):+.2f}%</td><td>{pct(v['contrast']['hidden']['comparison']):+.2f}%</td>"
        f"<td><b>{100 * v['contrast']['hidden']['diff']:+.2f}</b> <small>[{100 * v['contrast']['hidden']['lo']:+.2f}, {100 * v['contrast']['hidden']['hi']:+.2f}]</small></td>"
        f"<td>{100 * v['contrast']['visible']['diff']:+.2f} <small>[{100 * v['contrast']['visible']['lo']:+.2f}, {100 * v['contrast']['visible']['hi']:+.2f}]</small></td></tr>"
        for r, v in out["vs_full"].items())
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Phase 2 follow-up</title><style>{CSS}</style></head><body>
<h1>Phase 2 follow-up: what the corpus fine-tune's gain comes from</h1>
<p>Every run is a LoRA fine-tune of the same pretrained proxy for 2,000 steps, scored on the same 792 real reference clips with
the same noise. "Unseen" and "seen" are the regions of a clip's later frames that its input frame doesn't or does show.</p>
{f'<p><b>Not scored yet:</b> {", ".join(RUNS[r][0] for r in missing)}.</p>' if missing else ''}
<h2>Change against the pretrained model</h2><img src="img/followup_runs.png">
<table><tr><th>run</th>{head}</tr>{rows1}</table>
<p>Mean change, with a 95% interval from resampling scenes.</p>
<h2>Each corpus run against the full-corpus run, clip by clip</h2>
<table><tr><th>comparison</th>{head}</tr>{rows2}</table>
<p>"Seed 1 minus full" is two runs of the same design: its size is the noise floor for the other rows. ρ is the rank agreement
of the two runs' per-clip changes.</p>
<h2>Leave-out test (fixed in advance)</h2>
<p>Bedrooms and living rooms were left out of training. Per clip: the run's change minus the full run's, on ScanNet++. Left-out
side: {', '.join(sorted(LEFT_OUT))}. Comparison side: {', '.join(sorted(COMPARISON))}. Positive means the left-out room types
lost more gain than the others.</p>
<table><tr><th>comparison</th><th>left-out types</th><th>other types</th><th>difference, unseen (log × 100)</th><th>difference, seen</th></tr>{rows3}</table>
{'<img src="img/followup_leaveout.png">' if show else ''}
</body></html>"""
    (rep / "followup.html").write_text(page)
    print(rep / "followup.html", "| missing:", missing)


if __name__ == "__main__":
    main()
