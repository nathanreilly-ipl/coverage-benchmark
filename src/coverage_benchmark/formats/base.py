"""Synthetic formats (S), reference formats (R) and the visitor that converts one into the other.

An SFormat reads one kind of synthetic dataset directory; an RFormat reads one kind of reference
dataset directory and defines the space comparisons happen in: an embedding, a distance (k-NN
metrics) and a similarity (Vendi). `s.accept(r)` calls `r.visit_<s>(s)`, the conversion R
implements for that S; R raises UnsupportedConversion for every S it has no conversion for.

Both kinds are constructed from a directory plus string options (the CLI's --sopt / --ropt) and
expose a `validate(root)` classmethod that auto-detection calls before constructing anything.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    from .synthetic.agentic_renders import AgenticRenders
    from .synthetic.image_folder import ImageFolder
    from .synthetic.scene_corpus import SceneCorpus

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


class FormatError(ValueError):
    """A directory or an option a format cannot work with."""


class UnsupportedConversion(FormatError):
    def __init__(self, r: RFormat, s: SFormat):
        super().__init__(f"reference format {r.name!r} has no conversion from synthetic format {s.name!r}")


@dataclass(frozen=True)
class Validation:
    ok: bool
    reason: str

    @classmethod
    def accept(cls, reason: str = "") -> Validation:
        return cls(True, reason)

    @classmethod
    def reject(cls, reason: str) -> Validation:
        return cls(False, reason)


@dataclass(frozen=True)
class Item:
    """One image of a dataset: a stable id, the file, an optional label (room type, category)."""
    id: str
    path: Path
    label: str | None = None


@dataclass
class EmbeddingSet:
    X: np.ndarray                        # (n, d) float32
    ids: list[str]
    labels: list[str | None]
    provenance: dict = field(default_factory=dict)
    sources: list[str] | None = None     # the file each row came from, when items are files (preview sheets)
    categories: list[str] | None = None  # shared category per row (categories.py), set by the run
    groups: list[str] | None = None      # the unit each row belongs to when rows are not independent
                                         # (a scene's renders); cross-fitting keeps a group in one fold

    def __post_init__(self):
        if not (len(self.X) == len(self.ids) == len(self.labels)):
            raise ValueError(f"{len(self.X)} rows, {len(self.ids)} ids, {len(self.labels)} labels")
        for name in ("sources", "categories", "groups"):
            v = getattr(self, name)
            if v is not None and len(v) != len(self.ids):
                raise ValueError(f"{len(v)} {name} for {len(self.ids)} rows")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("item ids are not unique")

    def __len__(self) -> int:
        return len(self.ids)


def visit_method(s_cls: type[SFormat]) -> str:
    """The RFormat method that converts `s_cls`: 'agentic-renders' -> 'visit_agentic_renders'."""
    return "visit_" + s_cls.name.replace("-", "_")


class SFormat(ABC):
    name: ClassVar[str]
    label_source: str | None = None      # which table of config/categories.yaml its labels use

    def __init__(self, root: Path):
        self.root = Path(root)

    @classmethod
    @abstractmethod
    def validate(cls, root: Path) -> Validation: ...

    @abstractmethod
    def accept(self, r: RFormat) -> EmbeddingSet: ...


class RFormat(ABC):
    """Concrete formats take `cache_dir` and `log` keywords besides their own options; `run`
    passes both."""
    name: ClassVar[str]
    centre: ClassVar[bool] = False       # adapt.centre auto: whether this space is centred on the reference mean

    label_source: str | None = None      # which table of config/categories.yaml its labels use

    def __init__(self, root: Path, cache_dir: Path | None = None, log=print):
        self.root = Path(root)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.log = log

    @classmethod
    @abstractmethod
    def validate(cls, root: Path) -> Validation: ...

    @abstractmethod
    def embed_reference(self, ids: set[str] | None = None) -> EmbeddingSet:
        """The reference rows (only those in `ids`, when given) in this space."""

    def reference_items(self) -> list[Item] | None:
        """The reference rows without embedding them (id, file, label), or None when the format
        cannot list them; a format that can serves as an adaptation pool (adapt.py)."""
        return None

    @abstractmethod
    def distance(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """(len(A), len(B)) distances; drives the k-NN metrics."""

    @abstractmethod
    def similarity(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """(len(A), len(B)) positive semi-definite kernel with unit diagonal; drives Vendi."""

    def kernel_features(self, X: np.ndarray) -> np.ndarray | None:
        """Features Phi with similarity(X, X) = Phi Phi^T, when the kernel has them (cheap Vendi)."""
        return None

    def null_samples(self, n: int, dim: int, rng: np.random.Generator) -> np.ndarray | None:
        """`n` contentless points of this space (the random floor's set), or None when the format
        cannot define them."""
        return None

    def mean_samples(self, ref: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray | None:
        """`n` near-copies of the mean of `ref` (the mean floor's set: a set that covers much of the
        reference only when the space has a hub), or None when the format cannot define them."""
        return None

    @classmethod
    def supports(cls, s_cls: type[SFormat]) -> bool:
        return getattr(cls, visit_method(s_cls)) is not getattr(RFormat, visit_method(s_cls))

    # One conversion per synthetic format; concrete reference formats override what they support.

    def visit_agentic_renders(self, s: AgenticRenders) -> EmbeddingSet:
        raise UnsupportedConversion(self, s)

    def visit_image_folder(self, s: ImageFolder) -> EmbeddingSet:
        raise UnsupportedConversion(self, s)

    def visit_scene_corpus(self, s: SceneCorpus) -> EmbeddingSet:
        raise UnsupportedConversion(self, s)


def construct(cls, root: Path, opts: dict[str, str], **context):
    """Instantiate a format with --sopt / --ropt options (plus `context` such as cache_dir),
    naming the options it accepts on error."""
    try:
        return cls(root, **opts, **context)
    except TypeError as e:
        import inspect
        params = inspect.signature(cls.__init__).parameters.values()
        names = [p.name for p in params if p.name not in ("self", "root", *context)
                 and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        more = " (and more, see the format's docstring)" if any(p.kind == p.VAR_KEYWORD for p in params) else ""
        raise FormatError(f"{cls.name}: {e}; options: {', '.join(names) or 'none'}{more}") from None
