import csv
import json

from conftest import write_render

from coverage_benchmark import cli
from coverage_benchmark.prepare.adapters.agentic_renders import AgenticRendersAdapter
from coverage_benchmark.prepare.stages import adapt
from coverage_benchmark.run import compare, summary


def _reference(tmp_path, n=40):
    src = tmp_path / "ref_renders"
    for i in range(n):
        write_render(src / f"house_{i // 4}", f"room_{i % 4}", room_type=("bedroom", "kitchen", "office")[i % 3], seed=5000 + i)
    adapt(AgenticRendersAdapter(src), tmp_path / "ref")
    return tmp_path / "ref"


def test_compare_end_to_end(render_tree, tmp_path, fake_embedder):
    ref = _reference(tmp_path)
    out = tmp_path / "out"
    report = compare(render_tree, ref, out, ropts={"embedder": "fake"}, k=3, repeats=3,
                     cache_dir=tmp_path / "cache", log=lambda *_: None)
    assert report["synthetic"]["format"] == "agentic-renders" and report["reference"]["format"] == "image-manifest-dinov2"
    assert report["synthetic"]["n"] == 16 and report["reference"]["n"] == 40
    m = report["matched"]
    assert m["ref_sample"] == 16 and m["repeats"] == 3 and m["ceiling"] is not None
    assert set(m["by_label"]) == {"bedroom", "kitchen", "office"}
    assert 0 <= m["metrics"]["coverage"]["mean"] <= 1
    for f in ("report.json", "reference_coverage.csv", "pca.png", "embeddings/synthetic.npz", "embeddings/reference.npz"):
        assert (out / f).exists(), f
    rows = list(csv.DictReader(open(out / "reference_coverage.csv")))
    assert len(rows) == 40 and set(rows[0]) == {"id", "label", "radius", "nearest_synthetic", "distance", "covered"}
    assert json.loads((out / "report.json").read_text())["k"] == 3
    assert "coverage" in summary(report)

    calls = fake_embedder.calls
    compare(render_tree, ref, tmp_path / "out2", ropts={"embedder": "fake"}, k=3, repeats=3,
            cache_dir=tmp_path / "cache", plot=False, log=lambda *_: None)
    assert fake_embedder.calls == calls                    # every image came from the cache


def test_reference_where_option_narrows_without_touching_the_manifest(render_tree, tmp_path):
    ref = _reference(tmp_path)
    report = compare(render_tree, ref, tmp_path / "out", ropts={"embedder": "fake", "where": "label in bedroom,kitchen"},
                     k=3, repeats=2, plot=False, log=lambda *_: None)
    assert report["reference"]["n"] == 27
    assert len(list(csv.DictReader(open(ref / "manifest.csv")))) == 40


def test_cli_prepare_filter_run(render_tree, tmp_path, capsys):
    src = tmp_path / "ref_renders"
    for i in range(30):
        write_render(src / f"house_{i}", "room_0", room_type=("bedroom", "kitchen")[i % 2], seed=7000 + i)
    prep = tmp_path / "prep"
    assert cli.main(["prepare", "agentic-renders", "--src", str(src), "--out", str(prep), "--view", "corner_eye"]) == 0
    assert cli.main(["filter", str(prep), "--where", "label == bedroom", "--sheets"]) == 0
    assert (prep / "sheets" / "kept.jpg").exists()
    assert cli.main(["run", str(render_tree), str(prep), "-o", str(tmp_path / "o"), "--ropt", "embedder=fake",
                     "-k", "3", "--repeats", "2", "--no-cache", "--no-plot"]) == 0
    assert "agentic-renders (16) -> image-manifest-dinov2 (15)" in capsys.readouterr().out


def test_cli_formats_and_errors(capsys, tmp_path):
    assert cli.main(["formats"]) == 0
    out = capsys.readouterr().out
    assert "agentic-renders -> image-manifest-dinov2" in out and "places365" in out
    assert cli.main(["run", str(tmp_path), str(tmp_path), "-o", str(tmp_path / "o")]) == 2
    assert "no synthetic format accepts" in capsys.readouterr().err
