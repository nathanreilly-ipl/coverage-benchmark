import numpy as np
import pytest
from conftest import write_png, write_render

from coverage_benchmark.formats import registry
from coverage_benchmark.formats.base import (FormatError, RFormat, SFormat, UnsupportedConversion, Validation,
                                             construct, visit_method)
from coverage_benchmark.formats.synthetic.agentic_renders import AgenticRenders
from coverage_benchmark.formats.synthetic.image_folder import ImageFolder


def test_auto_detection_prefers_the_specific_format(render_tree):
    assert ImageFolder.validate(render_tree).ok             # the generic format would accept it too
    cls, checks = registry.select(render_tree, "auto", registry.SFORMATS, "synthetic")
    assert cls is AgenticRenders and [n for n, _ in checks] == ["agentic-renders"]


def test_auto_detection_falls_through_with_reasons(tmp_path):
    for i in range(3):
        write_png(tmp_path / "imgs" / "living" / f"{i}.png", i)
    cls, checks = registry.select(tmp_path / "imgs", "auto", registry.SFORMATS, "synthetic")
    assert cls is ImageFolder
    assert checks[0][0] == "agentic-renders" and not checks[0][1].ok and checks[0][1].reason


def test_no_format_accepts_an_empty_directory(tmp_path):
    with pytest.raises(FormatError, match="agentic-renders: .*\n.*image-folder: "):
        registry.select(tmp_path, "auto", registry.SFORMATS, "synthetic")


def test_named_format_must_still_validate(tmp_path):
    write_png(tmp_path / "a.png", 0)
    with pytest.raises(FormatError, match="no synthetic format accepts"):
        registry.select(tmp_path, "agentic-renders", registry.SFORMATS, "synthetic")
    with pytest.raises(FormatError, match="unknown format"):
        registry.select(tmp_path, "nope", registry.SFORMATS, "synthetic")


def test_agentic_renders_reads_one_view_with_path_ids(render_tree):
    s = AgenticRenders(render_tree)
    items = s.items()
    assert len(items) == 16
    assert all("corner_eye_opposite" not in it.id for it in items)
    assert items[0].id == "scene_0/renders/corner_eye_v2_cycles__room_0"
    assert {it.label for it in items} == {"bedroom", "kitchen"}
    assert len(AgenticRenders(render_tree, view="corner_eye_opposite").items()) == 2


def test_agentic_renders_refuses_mixed_protocols(render_tree):
    write_render(render_tree / "scene_9", "room_0", protocol="cccc3333", seed=7)
    with pytest.raises(FormatError, match="2 camera protocols.*protocol=HASH"):
        AgenticRenders(render_tree)
    assert len(AgenticRenders(render_tree, protocol="cccc3333").items()) == 1


def test_image_folder_labels_are_parent_folders(tmp_path):
    write_png(tmp_path / "top.png", 0)
    write_png(tmp_path / "kitchen" / "a.jpg", 1)
    items = {it.id: it.label for it in ImageFolder(tmp_path).items()}
    assert items == {"top.png": None, "kitchen/a.jpg": "kitchen"}


class _Bare(RFormat):
    """A reference format with no conversions."""
    name = "bare"

    @classmethod
    def validate(cls, root):
        return Validation.accept()

    def embed_reference(self):
        raise NotImplementedError

    def distance(self, A, B):
        return 1 - A @ B.T

    def similarity(self, A, B):
        return A @ B.T


def test_every_synthetic_format_has_a_visit_method():
    for s in registry.SFORMATS:
        assert hasattr(RFormat, visit_method(s)), s.name


def test_supported_and_unsupported_conversions(render_tree, tmp_path):
    assert all(r.supports(s) for r in registry.RFORMATS for s in registry.SFORMATS)
    assert not _Bare.supports(AgenticRenders)
    with pytest.raises(UnsupportedConversion, match="'bare' has no conversion from synthetic format 'agentic-renders'"):
        AgenticRenders(render_tree).accept(_Bare(tmp_path))
    with pytest.raises(FormatError, match="formats that do: image-manifest-dinov2, image-manifest-clip, image-manifest-siglip"):
        registry.check_pair(AgenticRenders, _Bare)


def test_image_manifest_formats_share_a_layout_and_auto_takes_dinov2(render_tree, tmp_path):
    from coverage_benchmark.prepare.adapters.agentic_renders import AgenticRendersAdapter
    from coverage_benchmark.prepare.stages import adapt
    adapt(AgenticRendersAdapter(render_tree), tmp_path / "prep")
    assert all(r.validate(tmp_path / "prep").ok for r in registry.RFORMATS)
    cls, _ = registry.select(tmp_path / "prep", "auto", registry.RFORMATS, "reference")
    assert cls.name == "image-manifest-dinov2"
    cls, _ = registry.select(tmp_path / "prep", "image-manifest-clip", registry.RFORMATS, "reference")
    assert cls.embedder_name == "clip-dfn5b"
    cls, _ = registry.select(tmp_path / "prep", "image-manifest-siglip", registry.RFORMATS, "reference")
    assert cls.embedder_name == "siglip2-so400m"


def test_construct_names_the_accepted_options(render_tree):
    with pytest.raises(FormatError, match="options: view, protocol"):
        construct(AgenticRenders, render_tree, {"colour": "red"})
    assert construct(AgenticRenders, render_tree, {"view": "corner_eye"}).view == "corner_eye"
