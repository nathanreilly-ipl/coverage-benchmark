"""Category ablation of a finished run (`coverage-bench ablate RUN_DIR`): the run measured again
without each shared category's synthetic rows, from the vectors it saved, so the space is the run's
own and nothing is refitted.

Writes RUN_DIR/ablation/:
    without_<category>/  a run directory (report.json, CSVs, embeddings, the run's previews) measured
                         without that category's synthetic rows; its coverage sheet adds a focus
                         section of that category's reference rows (unless preview.sheet.coverage.focus
                         names others)
    summary.json         per ablation: the synthetic rows removed; coverage at matched size and on the
                         full reference, overall and per reference category; per reference label, the
                         rows covered on the full reference with and without them; and the same after
                         removing as many synthetic rows drawn at random, averaged over `controls` draws
    summary.txt          the table the command prints
    ablation.png         per category, coverage of its reference rows at matched size: by the full
                         run, without the category's synthetic rows, and without as many random ones;
                         and the coverage each ablation takes from every reference category

Matched-size coverage uses the run's reference subsamples (its ref_sample and seed) and the
full-reference decision the run's radii, so an ablation only ever loses coverage: what it loses is
what the removed rows alone covered. No random floor (it depends on the number of rows alone);
the mean floor is kept.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np

from . import config as configlib
from . import run as runlib
from .categories import NA
from .formats.base import EmbeddingSet
from .metrics import knn

ABLATION_DIR = "ablation"


class AblationError(ValueError):
    pass


def _subset(e: EmbeddingSet, keep: np.ndarray, note: dict) -> EmbeddingSet:
    pick = lambda v: None if v is None else [v[i] for i in np.flatnonzero(keep)]  # noqa: E731
    return EmbeddingSet(e.X[keep], pick(e.ids), pick(e.labels), {**e.provenance, "ablation": note},
                        pick(e.sources), pick(e.categories))


def _counts(covered: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    return {g: float(covered[groups == g].sum()) for g in dict.fromkeys(groups.tolist())}


def ablate(run_dir: Path, user_file: Path | None = None, sets=(), categories=None, controls: int = 20,
           log: Callable = print) -> dict:
    """Ablate `categories` (default: every shared category of the synthetic rows) from the run in
    `run_dir`; settings are the run's own, then `user_file` and `sets` over them. Returns the summary."""
    run_dir = Path(run_dir)
    out_root = run_dir / ABLATION_DIR
    if out_root.exists():
        raise AblationError(f"{out_root} exists; remove it to ablate again")
    rep = json.loads((run_dir / "report.json").read_text())
    base = runlib.saved_config(rep)                           # the run's settings and decision rule
    base["run"]["outputs"]["previews"] = True                  # every preview, unless --set says otherwise
    cfg = configlib.override(base, user_file, sets)
    m = cfg["run"]["metrics"]
    m["ref_sample"] = rep["matched"]["ref_sample"]          # the run's reference subsamples, so radii match
    m["random_floor"] = False
    cfg["run"]["outputs"]["unadapted"]["enabled"] = False
    syn, ref = runlib.load_saved(run_dir, rep, "synthetic"), runlib.load_saved(run_dir, rep, "reference")
    if syn.categories is None or ref.categories is None:
        raise AblationError(f"{run_dir} has no shared categories (run.categories) to ablate")
    syn_cat, ref_cat = np.asarray(syn.categories, dtype=object), np.asarray(ref.categories, dtype=object)
    present = [c for c in sorted(set(syn_cat.tolist())) if c != NA]
    unknown = sorted(set(categories or ()) - set(present))
    if unknown:
        raise AblationError(f"no synthetic rows of {unknown}; the run's synthetic categories are {', '.join(present)}")
    cats = list(categories) if categories else present
    e = runlib.from_report(rep, cfg, log)
    dist, k, chunk, rule = e.r.distance, m["k"], m["chunk"], m["decision"]
    pv = cfg["run"]["outputs"]["previews"]
    previews = configlib.PREVIEWS if pv is True else tuple(pv or ())
    labels = np.asarray([lab or "" for lab in ref.labels], dtype=object)

    def decision(X: np.ndarray) -> tuple[np.ndarray, float, dict[str, float]]:
        """Per reference row covered on the full reference (under the run's decision rule); coverage
        at matched size, overall and per reference category (over the rows drawn into the subsamples)."""
        full = knn.decide(ref.X, X, dist, k, rule, m["ref_sample"], chunk)
        res = knn.matched(ref.X, X, dist, k, m["ref_sample"], m["repeats"], m["seed"], {"category": ref_cat}, chunk)
        return (full.covered, res["metrics"]["coverage"]["mean"],
                {g: v["coverage"] for g, v in res["by_category"].items()})

    base, base_matched, base_by = decision(syn.X)
    summary = {
        "run": str(run_dir.resolve()), "variant": rep.get("variant"), "k": k, "ref_sample": m["ref_sample"],
        "n_synthetic": len(syn), "n_reference": len(ref), "controls": controls,
        "synthetic_categories": dict(Counter(syn_cat.tolist())),
        "reference_categories": dict(Counter(ref_cat.tolist())),
        "run_coverage": {"matched": base_matched, "full_reference": float(base.mean())},
        "run_covered": _counts(base, ref_cat),
        "run_matched": base_by,
        "ablations": {},
    }
    rng = np.random.default_rng(m["seed"])
    synth_dir, ref_dir = Path(rep["synthetic"]["dir"]), Path(rep["reference"]["dir"])
    for c in cats:
        keep = syn_cat != c
        note = {"without_category": c, "removed": int((~keep).sum()), "from_run": str(run_dir.resolve())}
        sub = _subset(syn, keep, note)
        cfg_c = copy.deepcopy(cfg)
        if not cfg_c["preview"]["sheet"]["coverage"]["focus"]:
            cfg_c["preview"]["sheet"]["coverage"]["focus"] = [c]
        log(f"ablation: without {c} ({note['removed']} of {len(syn)} synthetic rows)")
        variant = f"{rep.get('variant') or 'unadapted'}; ablation: without {c} ({note['removed']} synthetic rows)"
        rep_c = runlib._measure_and_write(out_root / f"without_{c}", e, sub, ref, cfg_c, synth_dir, ref_dir, previews,
                                          log, extra={"variant": variant, "adaptation": rep.get("adaptation"),
                                                      "iteration": rep.get("iteration"), "ablation": note})
        covered, matched, by = decision(sub.X)
        assert matched == rep_c["matched"]["metrics"]["coverage"]["mean"]
        ctrl_cov, ctrl_matched, ctrl_full, ctrl_by = [], [], [], []
        for _ in range(controls):
            drop = rng.choice(len(syn), note["removed"], replace=False)
            mask = np.ones(len(syn), bool)
            mask[drop] = False
            cv, mt, cb = decision(syn.X[mask])
            ctrl_cov.append(_counts(cv, ref_cat))
            ctrl_by.append(cb)
            ctrl_matched.append(mt)
            ctrl_full.append(float(cv.mean()))
        lost = []
        for lab in sorted(set(labels.tolist())):
            rows = labels == lab
            a, b = int(base[rows].sum()), int(covered[rows].sum())
            if a > b:
                lost.append({"label": lab, "category": Counter(ref_cat[rows].tolist()).most_common(1)[0][0],
                             "n": int(rows.sum()), "run": a, "without": b})
        lost.sort(key=lambda d: (d["without"] - d["run"], -d["n"], d["label"]))
        summary["ablations"][c] = {
            "dir": f"without_{c}", "removed": note["removed"],
            "coverage": {"matched": matched, "full_reference": float(covered.mean())},
            "covered": _counts(covered, ref_cat),
            "matched_by_category": by,
            "control": None if not controls else {
                "matched": float(np.mean(ctrl_matched)), "full_reference": float(np.mean(ctrl_full)),
                "covered": {g: float(np.mean([d[g] for d in ctrl_cov])) for g in summary["run_covered"]},
                "matched_by_category": {g: float(np.mean([d[g] for d in ctrl_by])) for g in base_by}},
            "labels_lost": lost,
            "previews": rep_c["outputs"].get("previews", []),
        }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    text = summary_text(summary)
    (out_root / "summary.txt").write_text(text + "\n")
    from .preview.ablation import ablation_plot
    summary["figure"] = ablation_plot(summary, cfg["preview"], out_root / "ablation.png").name
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def summary_text(s: dict) -> str:
    rc, cats, mb = s["reference_categories"], s["run_covered"], s["run_matched"]
    lines = [f"ablation of {s['run']}",
             f"  {s['variant']}" if s.get("variant") else "",
             (f"run: coverage {s['run_coverage']['matched']:.3f} at matched n={s['ref_sample']}, "
              f"{s['run_coverage']['full_reference']:.3f} on the full reference ({int(sum(cats.values()))} of "
              f"{s['n_reference']}); k={s['k']}")]
    ctrl = f"; random: without as many random rows, mean of {s['controls']} draws" if s["controls"] else ""
    lines.append(f"\nown: the ablated category's reference rows, covered at matched size and on the full reference{ctrl}")
    lines.append(f"{'without':14s} {'removed':>7s} {'coverage':>8s} {'random':>7s}   {'own, matched':>13s} {'random':>6s}"
                 f"   {'own, full reference':>20s} {'random':>6s}")
    nan = float("nan")
    for c, a in s["ablations"].items():
        n, before, after = rc.get(c, 0), int(cats.get(c, 0)), int(a["covered"].get(c, 0))
        ctl = a["control"] or {}
        lines.append(f"{c:14s} {a['removed']:7d} {a['coverage']['matched']:8.3f} {ctl.get('matched', nan):7.3f}   "
                     f"{mb.get(c, nan):5.2f} -> {a['matched_by_category'].get(c, nan):4.2f} "
                     f"{ctl.get('matched_by_category', {}).get(c, nan):6.2f}   "
                     f"{before:>5d} -> {after:>3d} of {n:<4d} {ctl.get('covered', {}).get(c, nan):6.1f}")
    for c, a in s["ablations"].items():
        top = ", ".join(f"{d['label']} {d['run']}->{d['without']}/{d['n']}" for d in a["labels_lost"][:8])
        lines.append(f"\nwithout {c}: reference labels losing covered rows on the full reference, most first:\n  {top or 'none'}")
    return "\n".join(line for line in lines if line != "")
