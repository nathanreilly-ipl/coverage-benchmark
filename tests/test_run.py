import csv
import json

import pytest
from conftest import write_render

from coverage_benchmark import cli, config
from coverage_benchmark.prepare.adapters.agentic_renders import AgenticRendersAdapter
from coverage_benchmark.prepare.stages import adapt
from coverage_benchmark.preview import RunOutputs, make_all
from coverage_benchmark.run import compare, summary

PREVIEWS = ("projection.png", "decision.png", "comparison_sheet.jpg")


def _reference(tmp_path, n=40):
    src = tmp_path / "ref_renders"
    for i in range(n):
        write_render(src / f"house_{i // 4}", f"room_{i % 4}", room_type=("bedroom", "kitchen", "office")[i % 3], seed=5000 + i)
    adapt(AgenticRendersAdapter(src), tmp_path / "ref")
    return tmp_path / "ref"


def _cfg(tmp_path, *sets, ropt=None):
    cfg = config.load(sets=["run.metrics.k=3", "run.metrics.repeats=3", f"embed.cache.dir={tmp_path / 'cache'}",
                            "preview.projection.method=pca", *sets])
    cfg["run"]["formats"]["ropt"].update(ropt or {})
    return cfg


def test_compare_end_to_end(render_tree, tmp_path, fake_embedder):
    ref = _reference(tmp_path)
    out = tmp_path / "out"
    report = compare(render_tree, ref, out, _cfg(tmp_path), log=lambda *_: None)
    assert report["synthetic"]["format"] == "agentic-renders" and report["reference"]["format"] == "image-manifest-dinov2"
    assert report["synthetic"]["n"] == 16 and report["reference"]["n"] == 40
    m = report["matched"]
    assert m["ref_sample"] == 16 and m["repeats"] == 3 and m["ceiling"] is not None
    assert set(m["by_label"]) == {"bedroom", "kitchen", "office"}
    assert 0 <= m["metrics"]["coverage"]["mean"] <= 1
    for f in ("report.json", "config.yaml", "reference_coverage.csv", "closest_pairs.csv", "embeddings/synthetic.npz",
              "embeddings/reference.npz", *PREVIEWS):
        assert (out / f).exists(), f
    assert report["outputs"]["previews"] == list(PREVIEWS)
    rows = list(csv.DictReader(open(out / "reference_coverage.csv")))
    assert len(rows) == 40 and set(rows[0]) == {"id", "label", "radius", "nearest_synthetic", "distance", "margin", "covered"}
    assert all((float(r["margin"]) < 1) == (r["covered"] == "1") for r in rows)
    pairs = list(csv.DictReader(open(out / "closest_pairs.csv")))
    assert len(pairs) == 16                                # every synthetic item used once at most
    assert len({p["reference_id"] for p in pairs}) == 16
    saved = json.loads((out / "report.json").read_text())
    assert saved["k"] == 3 and saved["config"]["run"]["metrics"]["k"] == 3
    assert "coverage" in summary(report)

    calls = fake_embedder.calls
    compare(render_tree, ref, tmp_path / "out2", _cfg(tmp_path, "run.outputs.previews=false"), log=lambda *_: None)
    assert fake_embedder.calls == calls                    # every image came from the cache
    assert not (tmp_path / "out2" / "decision.png").exists()


def test_previews_redraw_from_run_outputs(render_tree, tmp_path):
    ref = _reference(tmp_path)
    out = tmp_path / "out"
    compare(render_tree, ref, out, _cfg(tmp_path, "run.outputs.previews=false"), log=lambda *_: None)
    loaded = RunOutputs.load(out)
    assert len(loaded.margin) == 40 and ((loaded.margin < 1) == loaded.covered).all()
    for sets in (["preview.colour.by=covered", "preview.decision.scale=log"], ["preview.colour.margin_range=[0.5, 2]"],
                 ["preview.projection.max_reference_points=20", "preview.sheet.n_pairs=3"],
                 ["preview.projection.pca.fit_on=reference", "preview.projection.pca.components=[1, 3]"]):
        cfg = config.load(sets=["preview.projection.method=pca", *sets])["preview"]
        assert [p.name for p in make_all(out, cfg, log=lambda *_: None)] == list(PREVIEWS)


def test_umap_projection(render_tree, tmp_path):
    ref = _reference(tmp_path)
    out = tmp_path / "out"
    compare(render_tree, ref, out, _cfg(tmp_path, "run.outputs.previews=false"), log=lambda *_: None)
    cfg = config.load(sets=["preview.projection.method=umap", "preview.projection.umap.n_neighbors=5"])["preview"]
    assert cfg["projection"]["method"] == "umap"
    assert (out / "projection.png") in make_all(out, cfg, log=lambda *_: None)


def test_reference_where_option_narrows_without_touching_the_manifest(render_tree, tmp_path):
    ref = _reference(tmp_path)
    report = compare(render_tree, ref, tmp_path / "out", _cfg(tmp_path, "run.outputs.previews=false",
                                                              ropt={"where": "label in bedroom,kitchen"}),
                     log=lambda *_: None)
    assert report["reference"]["n"] == 27
    assert len(list(csv.DictReader(open(ref / "manifest.csv")))) == 40


def test_cli_prepare_filter_run_preview(render_tree, tmp_path, capsys):
    src = tmp_path / "ref_renders"
    for i in range(30):
        write_render(src / f"house_{i}", "room_0", room_type=("bedroom", "kitchen")[i % 2], seed=7000 + i)
    prep = tmp_path / "prep"
    assert cli.main(["prepare", "agentic-renders", "--src", str(src), "--out", str(prep)]) == 0
    assert json.loads((prep / "dataset.json").read_text())["stages"][0]["options"] == {"view": "corner_eye", "protocol": None}
    assert cli.main(["filter", str(prep), "--where", "label == bedroom", "--sheets", "--set", "prepare.sheets.n=4"]) == 0
    assert (prep / "sheets" / "kept.jpg").exists()
    out = tmp_path / "o"
    assert cli.main(["run", str(render_tree), str(prep), "-o", str(out),
                     "-k", "3", "--repeats", "2", "--no-cache", "--set", "preview.projection.method=pca"]) == 0
    printed = capsys.readouterr().out
    assert "agentic-renders (16) -> image-manifest-dinov2 (15)" in printed and "decision.png" in printed
    assert cli.main(["run", str(render_tree), str(prep), "-o", str(tmp_path / "clip"), "--rformat", "image-manifest-clip",
                     "-k", "3", "--repeats", "2", "--no-cache", "--no-preview"]) == 0
    assert "agentic-renders (16) -> image-manifest-clip (15)" in capsys.readouterr().out
    assert cli.main(["preview", str(out), "--set", "preview.projection.method=pca", "--set", "preview.colour.by=covered"]) == 0
    assert cli.main(["config", "preview", "--set", "preview.projection.method=pca"]) == 0
    assert "method: pca" in capsys.readouterr().out


def test_cli_formats_and_errors(capsys, tmp_path):
    assert cli.main(["formats"]) == 0
    out = capsys.readouterr().out
    assert "agentic-renders -> image-manifest-dinov2" in out and "places365" in out
    assert cli.main(["run", str(tmp_path), str(tmp_path), "-o", str(tmp_path / "o")]) == 2
    assert "no synthetic format accepts" in capsys.readouterr().err
    assert cli.main(["config", "--set", "preview.projection.method=tsne"]) == 2
    assert "must be one of" in capsys.readouterr().err
