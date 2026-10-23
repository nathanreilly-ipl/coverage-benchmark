"""Comparison sheet: a random sample of synthetic and of reference images, then the closest
synthetic/reference pairs as the run found them (closest_pairs.csv: greedy by distance, no image
used twice), captioned with distance and labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import style

GAP, PAD, CAP, LEFT = 6, 16, 34, 110


def _rgb(hex_: str) -> tuple[int, int, int]:
    return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5))


INK, INK2, MUTED, PAPER = _rgb(style.INK), _rgb(style.INK2), _rgb(style.MUTED), _rgb(style.SURFACE)
TILE = (236, 235, 230)


def _thumb(path: str, size) -> Image.Image:
    tile = Image.new("RGB", size, TILE)
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail(size)
            tile.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    except OSError:
        ImageDraw.Draw(tile).text((8, size[1] // 2), "unreadable", fill=(160, 0, 0))
    return tile


def _clip(draw, text: str, font, width: int) -> str:
    while text and draw.textlength(text, font=font) > width:
        text = text[:-1]
    return text


def comparison_sheet(out, cfg: dict, path: Path) -> Path:
    c = cfg["sheet"]
    thumb = tuple(c["thumb"])
    rng = np.random.default_rng(c["seed"])
    syn, ref = out.syn, out.ref
    rs = rng.choice(len(syn.ids), min(c["n_random"], len(syn.ids)), replace=False)
    rr = rng.choice(len(ref.ids), min(c["n_random"], len(ref.ids)), replace=False)
    s_at = {i: n for n, i in enumerate(syn.ids)}
    r_at = {i: n for n, i in enumerate(ref.ids)}
    pairs = out.pairs[:c["n_pairs"]]
    per_row = c["pairs_per_row"]
    pair_w = 2 * thumb[0] + GAP

    pair_rows = (len(pairs) + per_row - 1) // per_row
    W = max(2 * PAD + LEFT + c["n_random"] * (thumb[0] + GAP), 2 * PAD + per_row * (pair_w + 3 * GAP))
    H = PAD + 96 + 2 * (thumb[1] + CAP + GAP) + 64 + pair_rows * (thumb[1] + CAP + 2 * GAP) + PAD
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    f_title = ImageFont.truetype(style.font_path(True), 22)
    f_head = ImageFont.truetype(style.font_path(True), 16)
    f_cap = ImageFont.truetype(style.font_path(), 13)
    f_small = ImageFont.truetype(style.font_path(), 12)

    rep = out.report
    nn = rep["nearest_neighbour"]
    d.text((PAD, PAD), f"{Path(rep['synthetic']['dir']).name} ({len(syn.ids)} synthetic)  vs  "
           f"{Path(rep['reference']['dir']).name} ({len(ref.ids)} reference)", fill=INK, font=f_title)
    metric = rep["reference"]["provenance"].get("distance", "the reference format's")
    variant = f" ({rep['variant']})" if rep.get("variant") else ""
    d.text((PAD, PAD + 32), f"{metric} distance in {rep['reference']['format']}{variant}.  Reference -> nearest synthetic: median "
           f"{nn['reference_to_synthetic']['median']:.3f};  reference -> nearest reference: median "
           f"{nn['within_reference']['median']:.3f}", fill=INK2, font=f_small)

    y = PAD + 60
    d.text((PAD, y), f"Random sample (seed {c['seed']})", fill=INK, font=f_head)
    y += 36
    for name, idx, emb in (("synthetic", rs, syn), ("reference", rr, ref)):
        d.text((PAD, y + thumb[1] // 2 - 8), name, fill=INK2, font=f_cap)
        for col, i in enumerate(idx):
            x = PAD + LEFT + col * (thumb[0] + GAP)
            img.paste(_thumb(emb.sources[i], thumb), (x, y))
            d.text((x + 2, y + thumb[1] + 4), _clip(d, emb.labels[i] or "-", f_cap, thumb[0] - 4), fill=INK, font=f_cap)
            d.text((x + 2, y + thumb[1] + 19), _clip(d, Path(emb.ids[i]).name, f_small, thumb[0] - 4), fill=MUTED, font=f_small)
        y += thumb[1] + CAP + GAP

    y += 20
    d.text((PAD, y), "Closest pairs: synthetic (left) and reference (right), each image used once", fill=INK, font=f_head)
    y += 44
    for n, (sid, rid, dist) in enumerate(pairs):
        i, j = s_at[sid], r_at[rid]
        row, col = divmod(n, per_row)
        x = PAD + col * (pair_w + 3 * GAP)
        yy = y + row * (thumb[1] + CAP + 2 * GAP)
        img.paste(_thumb(syn.sources[i], thumb), (x, yy))
        img.paste(_thumb(ref.sources[j], thumb), (x + thumb[0] + GAP, yy))
        cap = f"d = {dist:.3f}   {syn.labels[i] or '-'}  /  {ref.labels[j] or '-'}"
        d.text((x + 2, yy + thumb[1] + 4), _clip(d, cap, f_cap, pair_w - 4), fill=INK, font=f_cap)
        d.text((x + 2, yy + thumb[1] + 19), _clip(d, f"{Path(sid).name}  /  {Path(rid).name}", f_small, pair_w - 4),
               fill=MUTED, font=f_small)
    img.save(path, quality=90)
    return Path(path)
