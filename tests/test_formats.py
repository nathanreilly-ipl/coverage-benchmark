import numpy as np
import pytest
from conftest import FakeEmbedder, write_png, write_render, write_scene

from coverage_benchmark.formats import registry
from coverage_benchmark.formats.base import (FormatError, RFormat, SFormat, UnsupportedConversion, Validation,
                                             construct, visit_method)
from coverage_benchmark.formats.synthetic.agentic_renders import AgenticRenders
from coverage_benchmark.formats.synthetic.image_folder import ImageFolder
from coverage_benchmark.formats.synthetic.scene_corpus import SceneCorpus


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
    with pytest.raises(FormatError, match="agentic-renders: .*\n.*scene-corpus: .*\n.*image-folder: "):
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


def test_scene_corpus_is_detected_before_the_image_folder(scene_corpus):
    assert ImageFolder.validate(scene_corpus).ok
    cls, checks = registry.select(scene_corpus, "auto", registry.SFORMATS, "synthetic")
    assert cls is SceneCorpus and [n for n, _ in checks] == ["agentic-renders", "scene-corpus"]


def test_scene_corpus_reads_views_by_kind(scene_corpus):
    s = SceneCorpus(scene_corpus)
    assert [sc.id for sc in s.scenes] == ["bedroom__local-assets/0000", "bedroom__local-assets/0001",
                                          "game-room__local-assets/0000", "game-room__local-assets/0001"]
    assert [it.id for it in s.items()][:2] == ["bedroom__local-assets/0000/center_a", "bedroom__local-assets/0000/center_b"]
    assert {it.label for it in s.items()} == {"bedroom", "game-room"}
    assert len(SceneCorpus(scene_corpus, views="corner").items()) == 16
    assert len(SceneCorpus(scene_corpus, views="center,corner").items()) == 24
    assert SceneCorpus(scene_corpus).provenance()["scenes_by_room"] == {"bedroom": 2, "game-room": 2}
    with pytest.raises(FormatError, match="views='top'"):
        SceneCorpus(scene_corpus, views="top")
    with pytest.raises(FormatError, match="aggregate='max'"):
        SceneCorpus(scene_corpus, aggregate="max")


def test_scene_corpus_reads_only_the_rooms_named(scene_corpus):
    s = SceneCorpus(scene_corpus, rooms="game-room")
    assert {sc.room for sc in s.scenes} == {"game-room"} and s.provenance()["rooms"] == ["game-room"]
    with pytest.raises(FormatError, match="no rendered scenes of attic; rooms here: bedroom, game-room"):
        SceneCorpus(scene_corpus, rooms="bedroom,attic")


def test_scene_corpus_refuses_unknown_views(scene_corpus):
    write_scene(scene_corpus, "bedroom", 5, views=("center_a", "fisheye"))
    with pytest.raises(FormatError, match="'fisheye' is neither"):
        SceneCorpus(scene_corpus)


def test_scene_corpus_refuses_mixed_variants(scene_corpus):
    write_scene(scene_corpus, "bedroom", 0, variant="packed")
    with pytest.raises(FormatError, match="bedroom: local-assets, packed.*variant=NAME"):
        SceneCorpus(scene_corpus)
    assert [sc.id for sc in SceneCorpus(scene_corpus, variant="packed").scenes] == ["bedroom__packed/0000"]


def test_scene_corpus_rows_are_renders_or_scene_means(render_tree, scene_corpus, tmp_path):
    from coverage_benchmark.formats.reference.image_manifest import ImageManifestDinov2
    from coverage_benchmark.prepare.adapters.agentic_renders import AgenticRendersAdapter
    from coverage_benchmark.prepare.stages import adapt
    adapt(AgenticRendersAdapter(render_tree), tmp_path / "prep")
    r = ImageManifestDinov2(tmp_path / "prep")
    s = SceneCorpus(scene_corpus, views="center,corner", aggregate="mean")
    E = s.accept(r)
    assert E.ids == [sc.id for sc in s.scenes] and E.labels == ["bedroom", "bedroom", "game-room", "game-room"]
    assert all(src.endswith("/0000/renders/center_a.png") or src.endswith("/0001/renders/center_a.png") for src in E.sources)
    m = FakeEmbedder().embed([it.path for it in s.scenes[0].renders]).astype(np.float64).mean(0)
    np.testing.assert_allclose(E.X[0], m / np.linalg.norm(m), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(E.X, axis=1), 1, atol=1e-6)
    every = SceneCorpus(scene_corpus, views="center,corner").accept(r)       # aggregate=none, the default
    assert every.ids == [it.id for it in s.items()] and every.groups[:7] == ["bedroom__local-assets/0000"] * 6 + ["bedroom__local-assets/0001"]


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
