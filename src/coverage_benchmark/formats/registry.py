"""Registered formats in detection order, specific before generic, and their selection."""

from __future__ import annotations

from pathlib import Path

from .base import FormatError, RFormat, SFormat, Validation
from .reference.image_manifest import ImageManifestClip, ImageManifestDinov2, ImageManifestSiglip
from .synthetic.agentic_renders import AgenticRenders
from .synthetic.image_folder import ImageFolder
from .synthetic.scene_corpus import SceneCorpus

SFORMATS: list[type[SFormat]] = [AgenticRenders, SceneCorpus, ImageFolder]
# the image-manifest formats read the same layout: auto-detection takes DINOv2, --rformat names another
RFORMATS: list[type[RFormat]] = [ImageManifestDinov2, ImageManifestClip, ImageManifestSiglip]


def _by_name(name: str, candidates: list[type]) -> type:
    for c in candidates:
        if c.name == name:
            return c
    raise FormatError(f"unknown format {name!r}; known: {', '.join(c.name for c in candidates)}")


def select(root: Path, choice: str, candidates: list[type], kind: str) -> tuple[type, list[tuple[str, Validation]]]:
    """The format for `root`: the first in `candidates` whose validate() passes when `choice` is
    'auto', else the named one, which must still validate. Returns it with every check made."""
    root = Path(root)
    if not root.is_dir():
        raise FormatError(f"{kind} directory {root} does not exist")
    pool = candidates if choice == "auto" else [_by_name(choice, candidates)]
    checks = []
    for c in pool:
        v = c.validate(root)
        checks.append((c.name, v))
        if v.ok:
            return c, checks
    lines = "\n".join(f"  {name}: {v.reason}" for name, v in checks)
    raise FormatError(f"no {kind} format accepts {root}:\n{lines}")


def check_pair(s_cls: type[SFormat], r_cls: type[RFormat]) -> None:
    if not r_cls.supports(s_cls):
        able = [r.name for r in RFORMATS if r.supports(s_cls)]
        raise FormatError(f"reference format {r_cls.name!r} has no conversion from {s_cls.name!r}; "
                          f"formats that do: {', '.join(able) or 'none'}")
