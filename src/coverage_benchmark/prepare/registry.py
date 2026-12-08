"""Adapters and annotators by name. Annotator factories import lazily (they pull in torch)."""

from __future__ import annotations

from typing import Callable

from .adapters.agentic_renders import AgenticRendersAdapter
from .adapters.places365 import Places365
from .base import Adapter

ADAPTERS: dict[str, type[Adapter]] = {a.name: a for a in (Places365, AgenticRendersAdapter)}


def _person(**opts):
    from .annotators.person import PersonAnnotator
    return PersonAnnotator(**opts)


def _room_view(**opts):
    from .annotators.room_view import RoomViewAnnotator
    return RoomViewAnnotator(**opts)


def _holdout(**opts):
    from .annotators.holdout import HoldoutAnnotator
    return HoldoutAnnotator(**opts)


ANNOTATORS: dict[str, Callable] = {"person": _person, "room_view": _room_view, "holdout": _holdout}


def make_annotator(name: str, **opts):
    if name not in ANNOTATORS:
        raise ValueError(f"unknown annotator {name!r}; known: {', '.join(ANNOTATORS)}")
    return ANNOTATORS[name](**opts)
