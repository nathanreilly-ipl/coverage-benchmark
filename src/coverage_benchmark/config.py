"""Settings for every pipeline step, one YAML file per step under config/.

    config/prepare.yaml   adapter defaults, annotator models and settings, contact sheets
    config/embed.yaml     embedder models and batching, the embedding cache
    config/run.yaml       format choice, adaptation, k-NN metrics, what a run writes
    config/preview.yaml   the preview images written after a run

DEFAULTS below define which settings exist. config/<step>.yaml is layered over them on every load,
then a user file (`--config FILE`, top-level keys are step names), then `--set STEP.KEY.PATH=VALUE`
(YAML values), each merged key by key. Unknown keys and invalid values are errors. CLI shortcuts
such as `-k` are --set overrides. A run writes the settings it resolved to its directory.

$COVERAGE_BENCH_CONFIG points at another config directory.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.environ.get("COVERAGE_BENCH_CONFIG", REPO_ROOT / "config"))
STEPS = ("prepare", "embed", "run", "preview")
PREVIEWS = ("projection", "decision", "sheet", "categories")

DEFAULTS: dict = {
    "prepare": {
        "adapters": {
            "places365": {"split": "val", "images": None, "categories": None, "per_category": None, "limit": None,
                          "seed": 0},
            "agentic-renders": {"view": "corner_eye", "protocol": None},
        },
        "annotators": {
            "person": {"model_id": "PekingU/rtdetr_r50vd_coco_o365", "revision": "457857cec8ac28ddede40ecee9eed2beca321af8",
                       "device": "auto", "batch": 32, "workers": 8, "floor": 0.3},
            "room_view": {"labels": "config/room_view_labels.csv", "labels_root": "/mnt/data/nathan.reilly/datasets/places365",
                          "folds": 10, "seed": 0},
            "holdout": {"parts": 100, "salt": "coverage-benchmark/holdout/0"},
        },
        "sheets": {"n": 36, "seed": 0, "thumb": [224, 168], "cols": 6},
    },
    "embed": {
        "embedders": {
            "dinov2-base": {"model_id": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
                            "device": "auto", "batch": 64, "workers": 8},
            "clip-dfn5b": {"model_id": "apple/DFN5B-CLIP-ViT-H-14-378", "revision": "01b771ed0d1395ca5ffdd279897d665ebe00dfd2",
                           "architecture": "ViT-H-14-378-quickgelu", "device": "auto", "batch": 32, "workers": 8},
            "siglip2-so400m": {"model_id": "google/siglip2-so400m-patch14-384",
                               "revision": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                               "device": "auto", "batch": 32, "workers": 8},
        },
        "cache": {"enabled": True, "dir": "~/.cache/coverage-benchmark"},
    },
    "run": {
        "reference": "data/places365_val_indoor",
        "formats": {"sformat": "auto", "rformat": "auto", "sopt": {}, "ropt": {}},
        "categories": "config/categories.yaml",
        "adapt": {"pool": "data/places365_train_indoor", "pool_where": None, "centre": "auto", "offsets": True, "min_synthetic": 10,
                  "min_pool": 50, "strip": True, "max_directions": 64, "pool_per_category": 2000, "folds": 2, "seed": 0,
                  "learned": None},
        "metrics": {"k": 5, "ref_sample": None, "repeats": 10, "seed": 0, "chunk": 2048, "random_floor": True,
                    "mean_floor": True, "decision": "matched"},
        "outputs": {"closest_pairs": 100, "previews": True,
                    "unadapted": {"enabled": True, "previews": ["projection"]}},
    },
    "preview": {
        "colour": {"by": "margin", "margin_range": "auto"},
        "projection": {"style": "blobs", "method": "pca", "max_reference_points": 5000, "seed": 0, "marker_size": 16,
                       "raster": [480, 384], "blobs": {"opacity": 0.6},
                       "pca": {"fit_on": "pooled", "components": [1, 2]},
                       "umap": {"metric": "cosine", "n_neighbors": 15, "min_dist": 0.1}},
        "decision": {"scale": "linear", "marker_size": 16},
        "sheet": {"mode": "coverage", "n_random": 8, "n_pairs": 12, "pairs_per_row": 4, "thumb": [256, 192], "seed": 0,
                  "coverage": {"areas": 6, "examples": 4, "pairs": 8, "covered_areas": 0, "covered_examples": 2,
                               "focus": []}},
        "categories": {"cols": 4, "max_panels": 16, "marker_size": 14},
        "figure": {"dpi": 140},
    },
}

# maps whose keys are data (format options, label names), not setting names
FREE = {("run", "formats", "sopt"), ("run", "formats", "ropt")}

ENUMS = {
    ("preview", "colour", "by"): ("margin", "covered"),
    ("preview", "projection", "method"): ("pca", "umap"),
    ("preview", "projection", "pca", "fit_on"): ("pooled", "reference"),
    ("preview", "decision", "scale"): ("linear", "log"),
}


class ConfigError(ValueError):
    pass


def merge(base: dict, override: dict | None, path: tuple = ()) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        here = path + (k,)
        if k not in out and path not in FREE:
            raise ConfigError(f"unknown setting {'.'.join(here)!r}")
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = merge(out[k], v, here)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_set(item: str) -> dict:
    """'preview.projection.method=pca' -> {'preview': {'projection': {'method': 'pca'}}} (YAML value)."""
    key, sep, value = item.partition("=")
    if not sep or not key.strip():
        raise ConfigError(f"--set expects STEP.KEY.PATH=VALUE, got {item!r}")
    try:
        node = yaml.safe_load(value) if value.strip() else None
    except yaml.YAMLError as e:
        raise ConfigError(f"cannot parse the value of {item!r}: {e}") from e
    for part in reversed(key.strip().split(".")):
        node = {part: node}
    return node


def _read(path: Path) -> dict:
    doc = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(doc, dict):
        raise ConfigError(f"{path}: the top level must be a mapping")
    return doc


def load(user_file: Path | None = None, sets=(), config_dir: Path | None = None) -> dict:
    """{step: settings} for every step: DEFAULTS < config/<step>.yaml < user_file < sets."""
    config_dir = CONFIG_DIR if config_dir is None else Path(config_dir)
    cfg = {}
    for step in STEPS:
        layer = copy.deepcopy(DEFAULTS[step])
        f = config_dir / f"{step}.yaml"
        if f.exists():
            try:
                layer = merge(layer, _read(f), (step,))
            except ConfigError as e:
                raise ConfigError(f"{f}: {e}") from None
        cfg[step] = layer
    return override(cfg, user_file, sets)


def override(cfg: dict, user_file: Path | None = None, sets=()) -> dict:
    """`cfg` ({step: settings}) with a --config file, then --set items, layered over it; validated."""
    cfg = copy.deepcopy(cfg)
    if user_file is not None:
        doc = _read(user_file)
        unknown = sorted(set(doc) - set(STEPS))
        if unknown:
            raise ConfigError(f"{user_file}: unknown steps {unknown}; top-level keys are {', '.join(STEPS)}")
        for step, part in doc.items():
            cfg[step] = merge(cfg[step], part, (step,))
    for item in sets:
        for step, part in parse_set(item).items():
            if step not in STEPS or not isinstance(part, dict):
                raise ConfigError(f"--set {item!r}: expected STEP.KEY.PATH=VALUE with STEP one of {', '.join(STEPS)}, "
                                  "e.g. run.metrics.k=7")
            cfg[step] = merge(cfg[step], part, (step,))
    validate(cfg)
    return cfg


def overlay(base: dict, over: dict) -> dict:
    """`base` with every value `over` holds for a key `base` has, key by key: a finished run's saved
    settings over the current defaults, where settings added since keep their defaults and ones
    removed since are dropped."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k in out:
            out[k] = overlay(out[k], v) if isinstance(out[k], dict) and isinstance(v, dict) else copy.deepcopy(v)
    return out


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _get(cfg: dict, path: tuple):
    node = cfg
    for p in path:
        node = node[p]
    return node


def validate(cfg: dict) -> dict:
    for path, allowed in ENUMS.items():
        v = _get(cfg, path)
        _check(v in allowed, f"{'.'.join(path)} must be one of {allowed}, got {v!r}")
    m = cfg["run"]["metrics"]
    _check(isinstance(m["k"], int) and m["k"] >= 1, "run.metrics.k must be an integer >= 1")
    _check(isinstance(m["repeats"], int) and m["repeats"] >= 1, "run.metrics.repeats must be an integer >= 1")
    _check(m["ref_sample"] is None or (isinstance(m["ref_sample"], int) and m["ref_sample"] > m["k"]),
           "run.metrics.ref_sample must be null or an integer above k")
    _check(isinstance(m["chunk"], int) and m["chunk"] >= 1, "run.metrics.chunk must be an integer >= 1")
    _check(isinstance(m["random_floor"], bool) and isinstance(m["mean_floor"], bool),
           "run.metrics.random_floor and mean_floor must be true or false")
    _check(m["decision"] in ("matched", "full"), f"run.metrics.decision must be matched or full, got {m['decision']!r}")
    a = cfg["run"]["adapt"]
    _check(a["pool"] is None or isinstance(a["pool"], str), "run.adapt.pool must be null or a path")
    _check(a["pool_where"] is None or isinstance(a["pool_where"], str),
           "run.adapt.pool_where must be null or a row filter (the filter's predicates, separated by ';')")
    _check(a["centre"] in ("auto", True, False), "run.adapt.centre must be auto, true or false")
    _check(all(isinstance(a[k], bool) for k in ("offsets", "strip")), "run.adapt.offsets and strip must be true or false")
    _check(all(isinstance(a[k], int) and a[k] >= 2 for k in ("min_synthetic", "min_pool")),
           "run.adapt.min_synthetic and min_pool must be integers >= 2")
    _check(isinstance(a["max_directions"], int) and a["max_directions"] >= 1, "run.adapt.max_directions must be an integer >= 1")
    _check(a["pool_per_category"] is None or (isinstance(a["pool_per_category"], int) and a["pool_per_category"] >= 2),
           "run.adapt.pool_per_category must be null or an integer >= 2")
    _check(isinstance(a["folds"], int) and a["folds"] >= 1, "run.adapt.folds must be an integer >= 1 (1 = no cross-fitting)")
    _check(isinstance(a["seed"], int), "run.adapt.seed must be an integer")
    _check(a["learned"] is None or isinstance(a["learned"], str),
           "run.adapt.learned must be null or a path to a directions file (coverage-iterate's round_NN/directions.npz)")
    mr = cfg["preview"]["colour"]["margin_range"]
    _check(mr == "auto" or (isinstance(mr, list) and len(mr) == 2 and 0 < mr[0] < 1 < mr[1]),
           "preview.colour.margin_range must be auto or [lo, hi] with 0 < lo < 1 < hi")
    for path in (("preview", "sheet", "thumb"), ("prepare", "sheets", "thumb")):
        t = _get(cfg, path)
        _check(isinstance(t, list) and len(t) == 2 and all(isinstance(x, int) and x > 0 for x in t),
               f"{'.'.join(path)} must be [width, height]")
    ps = cfg["preview"]["sheet"]
    _check(ps["mode"] in ("coverage", "pairs"), "preview.sheet.mode must be coverage or pairs")
    _check(all(isinstance(ps["coverage"][k], int) and ps["coverage"][k] >= 1 for k in ("areas", "examples", "pairs")),
           "preview.sheet.coverage: areas, examples and pairs must be integers >= 1")
    _check(isinstance(ps["coverage"]["covered_areas"], int) and ps["coverage"]["covered_areas"] >= 0
           and isinstance(ps["coverage"]["covered_examples"], int) and 1 <= ps["coverage"]["covered_examples"] <= 10,
           "preview.sheet.coverage: covered_areas must be an integer >= 0, covered_examples one from 1 to 10")
    _check(isinstance(ps["coverage"]["focus"], list) and all(isinstance(f, str) for f in ps["coverage"]["focus"]),
           "preview.sheet.coverage.focus must be a list of shared category names")
    pc = cfg["preview"]["categories"]
    _check(all(isinstance(pc[k], int) and pc[k] >= 1 for k in ("cols", "max_panels")) and pc["marker_size"] > 0,
           "preview.categories: cols and max_panels must be integers >= 1, marker_size > 0")
    p = cfg["preview"]["projection"]
    _check(p["style"] in ("blobs", "margin", "density"), "preview.projection.style must be blobs, margin or density")
    _check(isinstance(p["raster"], list) and len(p["raster"]) == 2 and all(isinstance(x, int) and x >= 16 for x in p["raster"]),
           "preview.projection.raster must be [width, height], at least 16 each")
    _check(0 < p["blobs"]["opacity"] <= 1, "preview.projection.blobs.opacity must be in (0, 1]")
    _check(p["max_reference_points"] is None or p["max_reference_points"] > 0,
           "preview.projection.max_reference_points must be null or > 0")
    c = p["pca"]["components"]
    _check(isinstance(c, list) and len(c) == 2 and all(isinstance(x, int) and x >= 1 for x in c) and c[0] != c[1],
           "preview.projection.pca.components must be two different component numbers, e.g. [1, 2]")
    pv = cfg["run"]["outputs"]["previews"]
    _check(isinstance(pv, bool) or (isinstance(pv, list) and set(pv) <= set(PREVIEWS)),
           f"run.outputs.previews must be true, false or a list of {', '.join(PREVIEWS)}")
    _check(cfg["run"]["categories"] is None or isinstance(cfg["run"]["categories"], str),
           "run.categories must be null or a path")
    _check(cfg["run"]["reference"] is None or isinstance(cfg["run"]["reference"], str),
           "run.reference must be null or a path")
    ua = cfg["run"]["outputs"]["unadapted"]
    _check(isinstance(ua["enabled"], bool), "run.outputs.unadapted.enabled must be true or false")
    _check(isinstance(ua["previews"], list) and set(ua["previews"]) <= set(PREVIEWS),
           f"run.outputs.unadapted.previews must be a list of {', '.join(PREVIEWS)}")
    return cfg


def dump(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=100)


def resolve_path(p: str | Path) -> Path:
    """A path from the settings: ~ expanded, relative paths taken from the repository root."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else REPO_ROOT / p


def cache_dir(cfg: dict) -> Path | None:
    c = cfg["embed"]["cache"]
    return Path(os.path.expanduser(c["dir"])) if c["enabled"] else None
