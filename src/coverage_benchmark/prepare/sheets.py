"""Contact sheets of a prepared directory for spot checks: a random sample of kept rows, and of
the rows each filter reason rejects, captioned with the values of the columns in play.
Settings: config/prepare.yaml `sheets` (n, seed, thumb, cols)."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path

from .layout import Manifest

CAPTION = 30


def _caption_columns(reason: str) -> list[str]:
    m = re.match(r"^(?:fails|missing|non-numeric) (\S+)", reason)
    return [m.group(1)] if m else []


def _sheet(m: Manifest, rows: list[dict], columns: list[str], title: str, out: Path, thumb, cols: int) -> Path:
    from PIL import Image, ImageDraw
    n_rows = max(1, (len(rows) + cols - 1) // cols)
    W, H = cols * thumb[0], 24 + n_rows * (thumb[1] + CAPTION)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 6), title, fill=(20, 20, 20))
    for i, r in enumerate(rows):
        x, y = (i % cols) * thumb[0], 24 + (i // cols) * (thumb[1] + CAPTION)
        try:
            with Image.open(m.image_path(r)) as im:
                im = im.convert("RGB")
                im.thumbnail(thumb)
                sheet.paste(im, (x + (thumb[0] - im.width) // 2, y))
        except OSError:
            draw.text((x + 6, y + thumb[1] // 2), "unreadable", fill=(160, 0, 0))
        vals = " ".join(f"{c.split('.')[-1]}={r.get(c, '')}" for c in columns)
        draw.text((x + 4, y + thumb[1] + 2), f"{r['label'][:28]}", fill=(20, 20, 20))
        draw.text((x + 4, y + thumb[1] + 15), vals[:36], fill=(90, 90, 90))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def write_sheets(m: Manifest, settings: dict) -> list[Path]:
    n, thumb, cols = settings["n"], tuple(settings["thumb"]), settings["cols"]
    rng = random.Random(settings["seed"])
    out_dir = m.root / "sheets"
    by_reason = defaultdict(list)
    for r in m.rows:
        for why in filter(None, r["reason"].split("; ")):
            by_reason[why].append(r)
    annotators = {s["name"] for s in m.meta.get("stages", []) if s["stage"] == "annotate"}
    annotated = [c for c in m.columns if c.split(".")[0] in annotators]
    kept = m.kept()
    written = [_sheet(m, rng.sample(kept, min(n, len(kept))), annotated,
                      f"kept: {min(n, len(kept))} of {len(kept)}", out_dir / "kept.jpg", thumb, cols)]
    for i, (why, rows) in enumerate(sorted(by_reason.items())):
        slug = re.sub(r"[^A-Za-z0-9]+", "_", why).strip("_")[:60]
        written.append(_sheet(m, rng.sample(rows, min(n, len(rows))), _caption_columns(why),
                              f"rejected ({why}): {min(n, len(rows))} of {len(rows)}",
                              out_dir / f"rejected_{i:02d}_{slug}.jpg", thumb, cols))
    return written
