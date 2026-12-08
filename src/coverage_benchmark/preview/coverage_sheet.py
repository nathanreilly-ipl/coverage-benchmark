"""Coverage sheet (preview.sheet.mode: coverage): what the synthetic set misses and what it covers,
as images, each beside the projection with its rows highlighted.

- Uncovered areas: the reference rows no synthetic row covers, grouped into `areas` clusters in the
  embedding (k-means on the vectors, seeded), largest first. Each shows its `examples` rows nearest
  the cluster's centre, numbered on the projection, where the area's other rows are drawn too.
- Covered pairs: covered reference rows beside the synthetic row nearest them, most clearly covered
  (lowest margin) first, each synthetic row used once; the projection joins the two.
- Covered areas (`covered_areas` above 0, in place of the covered pairs): the covered reference rows
  grouped the same way. Each shows the `covered_examples` synthetic rows that are the nearest
  synthetic row of most of its rows, above its `covered_examples` rows nearest the centre.
- Focus categories (`focus`): for each shared category named, every reference row of it (up to
  FOCUS_MAX), covered or not, under its nearest synthetic row, most clearly covered first, whether
  or not it shows up in the two sections above.

Every reference row is drawn with its decision as reference_coverage.csv records it
(run.metrics.decision). `sheet()` takes plain
arrays, so a caller can draw one for embeddings that are not a run's (e.g. after a projection).
"""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import style
from .sheet import INK, INK2, MUTED, PAPER, _clip, _thumb

GAP, PAD = 8, 16
FOCUS_MAX = 48              # reference images a focus section shows at most


def kmeans(X: np.ndarray, k: int, seed: int, iters: int = 60) -> np.ndarray:
    """Cluster labels for the rows of X (k-means++ start, Lloyd iterations)."""
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    centres = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min([((X - c) ** 2).sum(1) for c in centres], axis=0)
        centres.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
    C = np.array(centres)
    labels = np.zeros(len(X), dtype=int)
    sq = (X ** 2).sum(1)[:, None]
    for it in range(iters):
        new = (sq - 2 * X @ C.T + (C ** 2).sum(1)[None]).argmin(1)
        if it and (new == labels).all():
            break
        labels = new
        C = np.array([X[labels == j].mean(0) if (labels == j).any() else C[j] for j in range(k)])
    return labels


def uncovered_areas(X_ref: np.ndarray, covered: np.ndarray, n_areas: int, n_examples: int, seed: int) -> list[dict]:
    """[{'rows': reference indices, 'examples': the rows nearest the centre}], largest area first."""
    return group(X_ref, np.flatnonzero(~covered), n_areas, n_examples, seed)


def covered_areas(X_ref: np.ndarray, covered: np.ndarray, nearest: np.ndarray, n_areas: int, n_examples: int,
                  seed: int) -> list[dict]:
    """The covered rows grouped as uncovered_areas groups the uncovered ones; each area also has
    'renders': [(synthetic row, how many of its rows it is the nearest synthetic row of)], most
    first, and 'synthetic': the first n_examples of them."""
    areas = group(X_ref, np.flatnonzero(covered), n_areas, n_examples, seed)
    for a in areas:
        a["renders"] = Counter(int(nearest[i]) for i in a["rows"]).most_common()
        a["synthetic"] = [j for j, _ in a["renders"][:n_examples]]
    return areas


def group(X_ref: np.ndarray, rows: np.ndarray, n_areas: int, n_examples: int, seed: int) -> list[dict]:
    """The reference `rows` in `n_areas` k-means clusters of their vectors: [{'rows', 'examples': the
    rows nearest the centre}], largest first."""
    if not len(rows):
        return []
    X = X_ref[rows].astype(np.float64)
    labels = kmeans(X, n_areas, seed)
    areas = []
    for j in range(labels.max() + 1):
        members = rows[labels == j]
        if not len(members):
            continue
        centre = X[labels == j].mean(0)
        order = np.argsort(((X_ref[members] - centre) ** 2).sum(1))
        areas.append({"rows": members, "examples": members[order[:n_examples]]})
    return sorted(areas, key=lambda a: -len(a["rows"]))


def covered_pairs(covered: np.ndarray, nearest: np.ndarray, margin: np.ndarray, n: int) -> list[tuple[int, int]]:
    """(reference row, synthetic row), lowest margin first, each synthetic row once."""
    out, used = [], set()
    for i in np.flatnonzero(covered)[np.argsort(margin[covered], kind="stable")]:
        if nearest[i] not in used:
            out.append((int(i), int(nearest[i])))
            used.add(nearest[i])
        if len(out) == n:
            break
    return out


def _diagram(size, background, highlight) -> Image.Image:
    """The projection at `size` pixels in the blob style (`background(ax)`), then `highlight(ax)`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    fig.patch.set_facecolor(style.SURFACE)
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    background(ax)
    highlight(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(style.GRID)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return img


def sheet(X_ref, ys, yr, syn_sources, ref_sources, syn_labels, ref_labels, nearest, nearest_distance, radius,
          covered, c: dict, title: str, subtitle: str, syn_categories=None, ref_categories=None,
          vocab: list[str] | None = None, opacity: float = 0.6) -> Image.Image:
    """The sheet as an image. ys, yr: 2D positions of every synthetic and reference row; nearest:
    each reference row's nearest synthetic row (index); c: preview.sheet settings. The diagrams are
    in the blob style (blobs.py), from the categories when given."""
    import matplotlib.patheffects as pe

    from . import blobs
    sty = blobs.styles(syn_categories or [], vocab)
    ext = blobs.extent(ys, yr)
    washed = blobs.wash(yr, ref_categories, sty, ext, (240, 192), opacity)

    def background(ax):
        blobs.draw(ax, ys, yr, syn_categories, ref_categories, sty, ext, (240, 192), opacity, 7, syn_alpha=0.55,
                   washed=washed, line_width=0.7)
    ring = [pe.withStroke(linewidth=2.2, foreground=style.SURFACE)]
    cc = c["coverage"]
    thumb = tuple(c["thumb"])
    with np.errstate(divide="ignore", invalid="ignore"):
        margin = np.where(radius > 0, nearest_distance / radius, np.inf)
    areas = uncovered_areas(X_ref, covered, cc["areas"], cc["examples"], c["seed"])
    n_ca, ce = cc.get("covered_areas", 0), cc.get("covered_examples", 2)
    cov_areas = covered_areas(X_ref, covered, nearest, n_ca, ce, c["seed"]) if n_ca else []
    pairs = [] if n_ca else covered_pairs(covered, nearest, margin, cc["pairs"])
    cats = np.asarray(ref_categories if ref_categories is not None else [None] * len(covered), dtype=object)
    focus = {f: np.flatnonzero(cats == f)[np.argsort(margin[cats == f], kind="stable")] for f in cc.get("focus") or []}

    ex_cols = max(1, (cc["examples"] + 1) // 2)
    tcap = 18                                                       # a caption line under each thumbnail
    dh = 2 * (thumb[1] + tcap) + GAP                                # a diagram is two thumbnails tall
    dw = int(dh * 1.2)
    cap = 40
    area_w = dw + GAP + max(ex_cols, ce if n_ca else 0) * (thumb[0] + GAP)   # covered areas: ce across
    pair_w = dw + GAP + thumb[0] + GAP
    per_row_a, per_row_p = 2, 3
    W = 2 * PAD + max(per_row_a * area_w + (per_row_a - 1) * 3 * GAP, per_row_p * pair_w + (per_row_p - 1) * 3 * GAP)
    rows_a = (len(areas) + per_row_a - 1) // per_row_a
    rows_p = (len(cov_areas) + per_row_a - 1) // per_row_a if n_ca else (len(pairs) + per_row_p - 1) // per_row_p
    block_h = dh + cap + 2 * GAP
    f_cols = max(1, (W - 2 * PAD - dw - GAP) // (thumb[0] + GAP))   # synthetic-over-reference columns per row
    rows_f = {f: max(1, (min(len(r), FOCUS_MAX) + f_cols - 1) // f_cols) for f, r in focus.items()}
    H = (PAD + 80 + 44 + max(rows_a, 1) * block_h + 44 + max(rows_p, 1) * block_h
         + sum(44 + n * block_h for n in rows_f.values()) + PAD)
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    f_title = ImageFont.truetype(style.font_path(True), 22)
    f_head = ImageFont.truetype(style.font_path(True), 16)
    f_cap = ImageFont.truetype(style.font_path(), 13)
    f_small = ImageFont.truetype(style.font_path(), 12)
    d.text((PAD, PAD), title, fill=INK, font=f_title)
    d.text((PAD, PAD + 32), subtitle, fill=INK2, font=f_small)
    x = PAD                                                         # the washes' key
    for name, colour in [(k.replace("_", " "), v[0]) for k, v in sty.items()] + [("every other reference image", blobs.OTHER)]:
        d.rectangle([x, PAD + 51, x + 12, PAD + 63], fill=colour)
        d.text((x + 17, PAD + 50), name, fill=INK2, font=f_small)
        x += 30 + int(d.textlength(name, font=f_small))

    n_ref = len(covered)
    y = PAD + 80
    d.text((PAD, y), f"Uncovered areas: the {int((~covered).sum())} uncovered reference images in {len(areas)} groups, "
           f"largest first; the numbered images are those nearest each group's centre (black on the projection)",
           fill=INK, font=f_head)
    y += 44
    if not areas:
        d.text((PAD, y), "every reference image is covered", fill=MUTED, font=f_cap)
    for n, a in enumerate(areas):
        row, col = divmod(n, per_row_a)
        x0, y0 = PAD + col * (area_w + 3 * GAP), y + row * block_h
        ex = a["examples"]

        def highlight(ax, a=a, ex=ex):
            pr = yr[a["rows"]]
            ax.scatter(pr[:, 0], pr[:, 1], s=8, color=style.INK, edgecolors=style.SURFACE, linewidths=0.3, zorder=4)
            ax.scatter(yr[ex, 0], yr[ex, 1], s=44, color=style.SURFACE, edgecolors=style.INK, linewidths=1.2, zorder=5)
            for k, i in enumerate(ex):
                ax.annotate(str(k + 1), yr[i], xytext=(5, 3), textcoords="offset points", fontsize=8.5,
                            color=style.INK, weight="bold", zorder=6, path_effects=ring)
        img.paste(_diagram((dw, dh), background, highlight), (x0, y0))
        for k, i in enumerate(ex):
            r_, c_ = divmod(k, ex_cols)
            tx, ty = x0 + dw + GAP + c_ * (thumb[0] + GAP), y0 + r_ * (thumb[1] + tcap + GAP)
            img.paste(_thumb(ref_sources[i], thumb), (tx, ty))
            d.text((tx, ty + thumb[1] + 2), _clip(d, f"{k + 1}  {ref_labels[i] or '-'}  ·  m {margin[i]:.2f}", f_small,
                                                  thumb[0]), fill=INK, font=f_small)
        top = Counter(ref_labels[i] or "-" for i in a["rows"]).most_common(3)
        d.text((x0, y0 + dh + 6), _clip(d, f"area {n + 1}: {len(a['rows'])} images ({len(a['rows']) / n_ref:.0%} of the "
                                          f"reference), median margin {np.median(margin[a['rows']]):.2f}", f_cap, area_w),
               fill=INK, font=f_cap)
        d.text((x0, y0 + dh + 22), _clip(d, "mostly " + ", ".join(f"{lab} {cnt}" for lab, cnt in top), f_small, area_w),
               fill=MUTED, font=f_small)

    y += max(rows_a, 1) * block_h
    if n_ca:
        d.text((PAD, y), f"Covered areas: the {int(covered.sum())} covered reference images in {len(cov_areas)} groups, "
               f"largest first; top, the synthetic images nearest most of the group's images (lettered); bottom, the "
               f"images nearest its centre (numbered)", fill=INK, font=f_head)
        y += 44
        if not cov_areas:
            d.text((PAD, y), "no reference image is covered", fill=MUTED, font=f_cap)
    else:
        d.text((PAD, y), f"Covered pairs: {int(covered.sum())} of {n_ref} reference images covered; the most clearly "
               f"covered, synthetic (top) and reference (bottom), each synthetic image once", fill=INK, font=f_head)
        y += 44
        if not pairs:
            d.text((PAD, y), "no reference image is covered", fill=MUTED, font=f_cap)
    for n, a in enumerate(cov_areas):
        row, col = divmod(n, per_row_a)
        x0, y0 = PAD + col * (area_w + 3 * GAP), y + row * block_h
        ex, js = a["examples"], a["synthetic"]

        def highlight(ax, a=a, ex=ex, js=js):
            pr = yr[a["rows"]]
            ax.scatter(pr[:, 0], pr[:, 1], s=8, color=style.INK, edgecolors=style.SURFACE, linewidths=0.3, zorder=4)
            rest = [j for j, _ in a["renders"] if j not in js]
            if rest:
                ax.scatter(ys[rest, 0], ys[rest, 1], s=20, marker="D", color=style.SURFACE, edgecolors=style.INK,
                           linewidths=0.8, zorder=5)
            ax.scatter(ys[js, 0], ys[js, 1], s=58, marker="D", color=style.INK, edgecolors=style.SURFACE,
                       linewidths=1.0, zorder=6)
            ax.scatter(yr[ex, 0], yr[ex, 1], s=44, color=style.SURFACE, edgecolors=style.INK, linewidths=1.2, zorder=6)
            for k, j in enumerate(js):
                ax.annotate("abcdefghij"[k], ys[j], xytext=(5, 3), textcoords="offset points", fontsize=8.5,
                            color=style.INK, weight="bold", zorder=7, path_effects=ring)
            for k, i in enumerate(ex):
                ax.annotate(str(k + 1), yr[i], xytext=(5, 3), textcoords="offset points", fontsize=8.5,
                            color=style.INK, weight="bold", zorder=7, path_effects=ring)
        img.paste(_diagram((dw, dh), background, highlight), (x0, y0))
        nearest_of = dict(a["renders"])
        for k, j in enumerate(js):
            tx = x0 + dw + GAP + k * (thumb[0] + GAP)
            img.paste(_thumb(syn_sources[j], thumb), (tx, y0))
            d.text((tx, y0 + thumb[1] + 2), _clip(d, f"{'abcdefghij'[k]}  {syn_labels[j] or '-'}  ·  nearest to "
                                                  f"{nearest_of[j]}", f_small, thumb[0]), fill=INK, font=f_small)
        for k, i in enumerate(ex):
            tx, ty = x0 + dw + GAP + k * (thumb[0] + GAP), y0 + thumb[1] + tcap + GAP
            img.paste(_thumb(ref_sources[i], thumb), (tx, ty))
            d.text((tx, ty + thumb[1] + 2), _clip(d, f"{k + 1}  {ref_labels[i] or '-'}  ·  m {margin[i]:.2f}", f_small,
                                                  thumb[0]), fill=INK, font=f_small)
        top = Counter(ref_labels[i] or "-" for i in a["rows"]).most_common(3)
        d.text((x0, y0 + dh + 6), _clip(d, f"area {n + 1}: {len(a['rows'])} images ({len(a['rows']) / n_ref:.0%} of the "
                                          f"reference), median margin {np.median(margin[a['rows']]):.2f}; nearest synthetic: "
                                          f"{len(a['renders'])} images", f_cap, area_w), fill=INK, font=f_cap)
        d.text((x0, y0 + dh + 22), _clip(d, "mostly " + ", ".join(f"{lab} {cnt}" for lab, cnt in top), f_small, area_w),
               fill=MUTED, font=f_small)
    for n, (i, j) in enumerate(pairs):
        row, col = divmod(n, per_row_p)
        x0, y0 = PAD + col * (pair_w + 3 * GAP), y + row * block_h

        def highlight(ax, i=i, j=j):
            ax.plot([ys[j, 0], yr[i, 0]], [ys[j, 1], yr[i, 1]], color=style.INK, lw=1.4, zorder=4, path_effects=ring)
            ax.scatter(*yr[i], s=64, color=style.SURFACE, edgecolors=style.INK, linewidths=1.4, zorder=5)
            ax.scatter(*ys[j], s=54, marker="D", color=style.INK, edgecolors=style.SURFACE, linewidths=0.9, zorder=5)
        img.paste(_diagram((dw, dh), background, highlight), (x0, y0))
        tx = x0 + dw + GAP
        img.paste(_thumb(syn_sources[j], thumb), (tx, y0))
        d.text((tx, y0 + thumb[1] + 2), _clip(d, f"synthetic: {syn_labels[j] or '-'}", f_small, thumb[0]), fill=INK,
               font=f_small)
        ty = y0 + thumb[1] + tcap + GAP
        img.paste(_thumb(ref_sources[i], thumb), (tx, ty))
        d.text((tx, ty + thumb[1] + 2), _clip(d, f"reference: {ref_labels[i] or '-'}", f_small, thumb[0]), fill=INK,
               font=f_small)
        d.text((x0, y0 + dh + 6), _clip(d, f"margin {margin[i]:.2f} · distance {nearest_distance[i]:.3f} · radius "
                                          f"{radius[i]:.3f}", f_cap, pair_w), fill=INK, font=f_cap)

    y += max(rows_p, 1) * block_h
    for f, rows in focus.items():
        shown, n_cov = rows[:FOCUS_MAX], int(covered[rows].sum())
        name = f.replace("_", " ").capitalize()
        d.text((PAD, y), f"{name}: all {len(rows)} reference images of the category, {n_cov} covered; each under its "
               f"nearest synthetic image, most clearly covered first" + (f" (the first {FOCUS_MAX})" if len(rows) > FOCUS_MAX else ""),
               fill=INK, font=f_head)
        y += 44
        if not len(rows):
            d.text((PAD, y), "no reference images of this category", fill=MUTED, font=f_cap)

        def highlight(ax, rows=shown):
            for i in rows:
                j = nearest[i]
                ax.plot([ys[j, 0], yr[i, 0]], [ys[j, 1], yr[i, 1]], color=style.INK, lw=0.7, alpha=0.6, zorder=3)
            cov, unc = [i for i in rows if covered[i]], [i for i in rows if not covered[i]]
            js = sorted({int(nearest[i]) for i in rows})
            ax.scatter(ys[js, 0], ys[js, 1], s=26, marker="D", color=style.INK, edgecolors=style.SURFACE, linewidths=0.7, zorder=5)
            ax.scatter(yr[cov, 0], yr[cov, 1], s=44, color=style.INK, edgecolors=style.SURFACE, linewidths=0.9, zorder=6)
            ax.scatter(yr[unc, 0], yr[unc, 1], s=44, color=style.SURFACE, edgecolors=style.INK, linewidths=1.3, zorder=6)
        if len(rows):
            img.paste(_diagram((dw, dh), background, highlight), (PAD, y))
            d.text((PAD, y + dh + 6), _clip(d, f"filled: covered, hollow: uncovered; diamonds: their nearest synthetic "
                                             f"images. Median margin {np.median(margin[rows]):.2f}", f_cap, dw), fill=INK, font=f_cap)
        for k, i in enumerate(shown):
            r_, c_ = divmod(k, f_cols)
            tx, ty = PAD + dw + GAP + c_ * (thumb[0] + GAP), y + r_ * block_h
            j = nearest[i]
            img.paste(_thumb(syn_sources[j], thumb), (tx, ty))
            d.text((tx, ty + thumb[1] + 2), _clip(d, f"nearest: {syn_labels[j] or '-'}", f_small, thumb[0]), fill=INK, font=f_small)
            ty += thumb[1] + tcap + GAP
            img.paste(_thumb(ref_sources[i], thumb), (tx, ty))
            d.text((tx, ty + thumb[1] + 2), _clip(d, f"{'covered' if covered[i] else 'uncovered'}  ·  m {margin[i]:.2f}  ·  "
                                                  f"{ref_labels[i] or '-'}", f_small, thumb[0]), fill=INK, font=f_small)
        y += rows_f[f] * block_h

    return img


def coverage_sheet(out, cfg: dict, path: Path) -> Path:
    """The sheet for a finished run (RunOutputs), on the projection preview.projection configures,
    fitted on every reference row."""
    from .projection import coordinates
    pc = copy.deepcopy(cfg)
    pc["projection"]["max_reference_points"] = None
    ys, yr, _, axis_labels, method = coordinates(out, pc)
    at = {sid: n for n, sid in enumerate(out.syn.ids)}
    nearest = np.array([at[s] for s in out.nearest_synthetic])
    rep = out.report
    m = rep["matched"]["metrics"]["coverage"]
    floor = rep.get("floor", {}).get("matched", {}).get("coverage", {}).get("mean")
    variant = f" ({rep['variant']})" if rep.get("variant") else ""
    title = (f"{Path(rep['synthetic']['dir']).name} ({len(out.syn.ids)} synthetic)  vs  "
             f"{Path(rep['reference']['dir']).name} ({len(out.ref.ids)} reference)")
    subtitle = (f"{rep['reference']['format']}{variant}; coverage at matched n {m['mean']:.3f}"
                + (f" (random floor {floor:.3f})" if floor is not None else "")
                + f"; {style.decision_phrase(rep)} {out.covered.mean():.3f}, drawn here. Projection: {method}, "
                f"{axis_labels[0]} x {axis_labels[1]}. Margin m = nearest-synthetic distance / radius, below 1 covered.")
    from .blobs import vocabulary
    img = sheet(out.ref.X, ys, yr, out.syn.sources, out.ref.sources, out.syn.labels, out.ref.labels, nearest,
                out.nearest_distance, out.radius, out.covered, cfg["sheet"], title, subtitle, out.syn.categories,
                out.ref.categories, vocabulary(out.report), cfg["projection"]["blobs"]["opacity"])
    img.save(path, quality=90)
    return Path(path)
