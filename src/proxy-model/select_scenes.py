"""Choose the reference scenes for phase 0 (a proof of concept): a stratified, seeded sample.

ScanNet++ (indoor only) comes with a room type per scene (metadata/scene_types.json). It is
pulled from S3 (pull.sh).

DL3DV-10K is read from the copies already on the cluster (dl3dv_local.py), so nothing is
pulled; every scene type counts, outdoor included. Its labels live on the dataset's preview page
(https://github.com/DL3DV-10K/Dataset/blob/main/visualize/index.html), which covers batches
1K-4K; `parse_dl3dv_labels` turns it into dl3dv_labels.csv. A scene is a candidate when its
local video and splat both exist. Groups are the page's top categories, plus "unlabelled".
Because the splat depth fails a reprojection check on some scenes, DL3DV gets a ranked candidate
list per group (dl3dv_candidates.csv), and episode building takes the first `quota` scenes of
each group that pass the check.

A pilot of three scenes per source comes first and is part of the reference.

uv run python src/proxy-model/select_scenes.py \\
    --scannetpp-types PATH/scene_types.json --dl3dv-preview PATH/index.html --out src/proxy-model/selection
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import dl3dv_local  # noqa: E402

SEED = 0

# ScanNet++ scene type -> group, and scenes per group
SCANNETPP_GROUPS = {
    "apartment": "apartment",
    "bedroom / hotel": "bedroom", "bedroom": "bedroom",
    "bathroom": "bathroom", "toilet": "bathroom",
    "kitchen": "kitchen",
    "living room / lounge": "living_room", "lounge": "living_room",
    "office": "office",
    "conference room": "conference_room",
    "classroom": "classroom",
    "storage / basement / garage": "storage", "laundry room": "storage", "utility area": "storage",
    "hallway": "hallway", "stairwell": "hallway",
}
SCANNETPP_QUOTA = {
    "apartment": 20, "bedroom": 20, "bathroom": 15, "kitchen": 15, "living_room": 15,
    "office": 15, "conference_room": 8, "classroom": 6, "storage": 6, "hallway": 4,
}
SCANNETPP_PILOT = ["bedroom", "kitchen", "living_room"]

# DL3DV top category -> scenes kept (after the depth check); homes and hotels weighted up
DL3DV_QUOTA_DEFAULT = 8
DL3DV_QUOTA = {"Hotels and Accommodations": 20, "Restaurants and Cafes": 10, "Shopping Centers": 10,
               "Education Institutions": 10, "Tech & Business": 10, "unlabelled": 8}
DL3DV_PILOT = ["Hotels and Accommodations", "Restaurants and Cafes", "Nature & Outdoors"]


def parse_dl3dv_labels(preview_html: Path) -> list[dict]:
    """Rows of the DL3DV preview page: hash, batch, bounded, reflection, transparency, lighting,
    category, top category, device."""
    s = preview_html.read_text(encoding="utf-8", errors="replace")
    keys = ["batch", "bounded", "reflection", "transparency", "lighting", "category", "top_category", "device"]
    rows = []
    for h, tds in re.findall(r"<figcaption>([0-9a-f]{64})</figcaption>.*?((?:<td>[^<]*</td>\s*)+)", s, re.S):
        vals = [html.unescape(v).strip() for v in re.findall(r"<td>([^<]*)</td>", tds)]
        rows.append({"hash": h, **dict(zip(keys, vals))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scannetpp-types", type=Path, required=True)
    ap.add_argument("--dl3dv-preview", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    # ScanNet++
    types = json.loads(a.scannetpp_types.read_text())
    by_group: dict[str, list[str]] = {}
    for sid, t in types.items():
        g = SCANNETPP_GROUPS.get(t.strip())
        if g:
            by_group.setdefault(g, []).append(sid)
    rng = random.Random(SEED)
    sc_chosen, sc_pilot = {}, []
    for g, n in SCANNETPP_QUOTA.items():
        pool = sorted(by_group.get(g, []))
        rng.shuffle(pool)
        sc_chosen[g] = pool[:n]
        if g in SCANNETPP_PILOT:
            sc_pilot.append(pool[0])
    sc_all = [s for g in SCANNETPP_QUOTA for s in sc_chosen[g]]

    # DL3DV: ranked local candidates per top category
    labels = parse_dl3dv_labels(a.dl3dv_preview)
    with open(a.out / "dl3dv_labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(labels[0]))
        w.writeheader()
        w.writerows(labels)
    dl_groups: dict[str, list[dict]] = {}
    for r in labels:
        key = f"{r['batch']}/{r['hash']}"
        if dl3dv_local.available(key):
            g = r["top_category"] if r["top_category"] not in ("", "nan") else "unlabelled"
            dl_groups.setdefault(g, []).append({**r, "key": key, "group": g})
    rng = random.Random(SEED + 1)
    cand_rows, dl_pilot = [], []
    for g in sorted(dl_groups):
        pool = sorted(dl_groups[g], key=lambda r: r["key"])
        rng.shuffle(pool)
        quota = DL3DV_QUOTA.get(g, DL3DV_QUOTA_DEFAULT)
        for rank, r in enumerate(pool):
            cand_rows.append({"key": r["key"], "group": g, "rank": rank, "quota": quota, "category": r["category"],
                              "bounded": r["bounded"], "lighting": r["lighting"], "reflection": r["reflection"]})
        if g in DL3DV_PILOT:
            dl_pilot.append(pool[0]["key"])
    with open(a.out / "dl3dv_candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cand_rows[0]))
        w.writeheader()
        w.writerows(cand_rows)

    def write(name, rows):
        (a.out / name).write_text("".join(r + "\n" for r in rows))

    write("scannetpp_reference.txt", sc_all)
    write("scannetpp_pilot.txt", sc_pilot)
    write("dl3dv_pilot.txt", dl_pilot)
    for stale in ("dl3dv_reference.txt",):
        (a.out / stale).unlink(missing_ok=True)

    summary = {
        "seed": SEED,
        "scannetpp": {"source": "S3 (pull.sh)",
                      "available_per_group": {g: len(v) for g, v in by_group.items()},
                      "chosen_per_group": {g: len(v) for g, v in sc_chosen.items()},
                      "total": len(sc_all), "pilot": sc_pilot},
        "dl3dv": {"source": "cluster: DL3DV-10K_clean video_4 + DL3DV-GS splat (no pull)",
                  "labelled_scenes": len(labels),
                  "available_per_group": {g: len(v) for g, v in sorted(dl_groups.items())},
                  "quota_per_group": {g: min(DL3DV_QUOTA.get(g, DL3DV_QUOTA_DEFAULT), len(v))
                                      for g, v in sorted(dl_groups.items())},
                  "total_quota": sum(min(DL3DV_QUOTA.get(g, DL3DV_QUOTA_DEFAULT), len(v)) for g, v in dl_groups.items()),
                  "pilot": dl_pilot},
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
