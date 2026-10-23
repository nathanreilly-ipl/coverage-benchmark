import json

import numpy as np
import pytest
from conftest import write_render

from coverage_benchmark import cli, config, domain
from coverage_benchmark.prepare.adapters.agentic_renders import AgenticRendersAdapter
from coverage_benchmark.prepare.stages import adapt
from coverage_benchmark.run import compare

LABELS = ["bedroom", "kitchen", "bathroom", "living_room", "dining_room"]


def _unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _toy(seed=0, d=32, offset=1.5):
    """Each label a content vector; synthetic rows carry a shared domain offset on top, and hold
    the labels in very different proportions from the reference (content imbalance)."""
    rng = np.random.default_rng(seed)
    content = {lab: rng.normal(size=d) * 2 for lab in LABELS}
    true = _unit(rng.normal(size=(1, d)))[0]
    counts_syn = {"bedroom": 40, "kitchen": 5, "bathroom": 5, "living_room": 30, "dining_room": 6}
    syn_l = [lab for lab, n in counts_syn.items() for _ in range(n)]
    ref_l = [lab for lab in LABELS for _ in range(25)]
    Xs = _unit(np.array([content[lab] + offset * true * 2 + rng.normal(size=d) for lab in syn_l]))
    Xr = _unit(np.array([content[lab] + rng.normal(size=d) for lab in ref_l]))
    return Xs, syn_l, Xr, ref_l, true


def test_matched_estimate_recovers_the_offset_despite_content_imbalance():
    Xs, sl, Xr, rl, true = _toy()
    D = domain.estimate(Xs, sl, Xr, rl, ["bedroom", "kitchen", "bathroom"])
    naive = _unit((Xs.mean(axis=0) - Xr.mean(axis=0))[None])[0]
    assert abs(D[0] @ true) > 0.9
    assert abs(D[0] @ true) > abs(naive @ true)              # full-set mean difference mixes in content


def test_projection_removes_the_direction_and_keeps_unit_rows():
    Xs, sl, Xr, rl, _ = _toy()
    D = domain.estimate(Xs, sl, Xr, rl, ["bedroom", "kitchen", "bathroom"], n_directions=2)
    assert np.allclose(D @ D.T, np.eye(2), atol=1e-9)
    Y = domain.project_out(Xs, D)
    assert np.allclose(Y @ D.T, 0, atol=1e-5) and np.allclose(np.linalg.norm(Y, axis=1), 1, atol=1e-5)


def test_holdout_checks_show_the_offset_removed_and_content_kept():
    Xs, sl, Xr, rl, _ = _toy()
    D = domain.estimate(Xs, sl, Xr, rl, ["bedroom", "kitchen", "bathroom"])
    c = domain.evaluate(Xs, sl, Xr, rl, D, {"fit": ["bedroom", "kitchen", "bathroom"], "holdout": ["living_room", "dining_room"]})
    h = c["holdout"]
    assert h["before"]["offset"] > 0.1                       # the fitted direction is there on unseen labels
    assert h["after"]["gap"] < h["before"]["gap"]
    assert h["after"]["render_nn"] < h["before"]["render_nn"]
    assert h["after"]["category"] >= h["before"]["category"]
    assert "holdout" in domain.summary(c)


def test_labels_must_exist_on_both_sides():
    Xs, sl, Xr, rl, _ = _toy()
    with pytest.raises(ValueError, match="'garage'"):
        domain.estimate(Xs, sl, Xr, rl, ["garage"])
    D = domain.estimate(Xs, sl, Xr, [{"bedroom": "bed"}.get(x, x) for x in rl], ["bedroom"], {"bedroom": "bed"})
    assert D.shape == (1, Xs.shape[1])


def _sets(tmp_path):
    syn, ref_src = tmp_path / "syn", tmp_path / "ref_src"
    for i in range(30):
        write_render(syn / f"s{i}", "room_0", room_type=LABELS[i % 5], seed=100 + i)
        write_render(ref_src / f"r{i}", "room_0", room_type=LABELS[i % 5], seed=900 + i)
    adapt(AgenticRendersAdapter(ref_src), tmp_path / "ref")
    return syn, tmp_path / "ref"


def test_domain_command_and_project_out_option(tmp_path, capsys):
    syn, ref = _sets(tmp_path)
    out = tmp_path / "dir.npz"
    assert cli.main(["domain", str(syn), str(ref), "-o", str(out), "--cache-dir",
                     str(tmp_path / "cache")]) == 0
    printed = capsys.readouterr().out
    assert "renders whose nearest neighbour is a render" in printed and "project_out=" in printed
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["fit_labels"] == ["bedroom", "kitchen", "bathroom"] and meta["embedder_tag"] == "fake@0"

    cfg = config.load(sets=["run.metrics.k=3", "run.metrics.repeats=2", "run.outputs.previews=false",
                            f"embed.cache.dir={tmp_path / 'cache'}"])
    cfg["run"]["formats"]["ropt"]["project_out"] = str(out)
    report = compare(syn, ref, tmp_path / "run", cfg, log=lambda *_: None)
    t = report["reference"]["provenance"]["transform"]
    assert t["project_out"] == str(out.resolve()) and t["n_directions"] == 1
    X = np.load(tmp_path / "run" / "embeddings" / "synthetic.npz")["X"]
    D = domain.Directions.load(out).D
    assert np.allclose(X @ D.T, 0, atol=1e-4)


def test_project_out_refuses_another_embedders_directions(tmp_path):
    syn, ref = _sets(tmp_path)
    out = tmp_path / "dir.npz"
    d = domain.Directions(np.eye(1, 48), {"format": domain.FORMAT, "embedder_tag": "dinov2-base@f9e44c81",
                                          "n_directions": 1, "fit_labels": ["bedroom"], "created_at": "-"})
    d.save(out)
    cfg = config.load(sets=["run.outputs.previews=false", "run.metrics.k=3"])
    cfg["run"]["formats"]["ropt"]["project_out"] = str(out)
    with pytest.raises(ValueError, match="estimated with dinov2-base@f9e44c81"):
        compare(syn, ref, tmp_path / "run", cfg, log=lambda *_: None)


def _fake_directions(path, dims=48):
    d = domain.Directions(np.eye(1, dims), {"format": domain.FORMAT, "embedder_tag": "fake@0", "n_directions": 1,
                                            "fit_labels": ["bedroom"], "created_at": "-"})
    return d.save(path)


def test_secondary_domain_removed_output_leaves_the_primary_untouched(tmp_path):
    syn, ref = _sets(tmp_path)
    path = _fake_directions(tmp_path / "dir.npz")
    sets = ["run.metrics.k=3", "run.metrics.repeats=2", "preview.projection.method=pca"]
    plain = compare(syn, ref, tmp_path / "plain", config.load(sets=sets + ["run.outputs.domain_removed.directions=[]"]),
                    log=lambda *_: None)
    both = compare(syn, ref, tmp_path / "both", config.load(sets=sets + [f"run.outputs.domain_removed.directions=[{path}]"]),
                   log=lambda *_: None)
    assert "domain_removed" not in plain["outputs"] and not (tmp_path / "plain" / "domain_removed").exists()
    assert both["matched"] == plain["matched"]                                   # primary metrics unchanged
    assert sorted(p.name for p in (tmp_path / "both").glob("*.png")) == ["decision.png", "projection.png"]
    sec = tmp_path / "both" / "domain_removed"
    assert both["outputs"]["domain_removed"]["previews"] == ["projection.png"]
    assert sorted(p.name for p in sec.glob("*.png")) == ["projection.png"]
    rep = json.loads((sec / "report.json").read_text())
    assert rep["variant"].startswith("domain direction removed") and rep["transform"]["project_out"] == str(path)
    X = np.load(sec / "embeddings" / "synthetic.npz")["X"]
    assert np.allclose(X[:, 0], 0, atol=1e-5)                                   # the direction (axis 0) is gone
    assert cli.main(["preview", str(tmp_path / "both"), "--set", "preview.projection.method=pca"]) == 0


def test_secondary_output_skips_with_a_reason(tmp_path):
    syn, ref = _sets(tmp_path)
    d = domain.Directions(np.eye(1, 48), {"format": domain.FORMAT, "embedder_tag": "dinov2-base@f9e44c81",
                                          "n_directions": 1, "fit_labels": ["bedroom"], "created_at": "-"})
    other = d.save(tmp_path / "other.npz")
    for directions, why in ((tmp_path / "missing.npz", "not found"), (other, "files for: dinov2-base@f9e44c81")):
        cfg = config.load(sets=["run.metrics.k=3", "run.metrics.repeats=2", "preview.projection.method=pca",
                                f"run.outputs.domain_removed.directions=[{directions}]"])
        rep = compare(syn, ref, tmp_path / "out", cfg, log=lambda *_: None)
        assert why in rep["outputs"]["domain_removed"]["skipped"]
        assert not (tmp_path / "out" / "domain_removed").exists()


def test_secondary_output_picks_the_file_of_the_runs_embedding(tmp_path):
    syn, ref = _sets(tmp_path)
    other = domain.Directions(np.eye(1, 48), {"format": domain.FORMAT, "embedder_tag": "clip@0", "n_directions": 1,
                                              "fit_labels": ["bedroom"], "created_at": "-"}).save(tmp_path / "clip.npz")
    mine = _fake_directions(tmp_path / "fake.npz")
    cfg = config.load(sets=["run.metrics.k=3", "run.metrics.repeats=2", "preview.projection.method=pca",
                            f"run.outputs.domain_removed.directions=[{tmp_path / 'nope.npz'}, {other}, {mine}]"])
    rep = compare(syn, ref, tmp_path / "out", cfg, log=lambda *_: None)
    assert rep["outputs"]["domain_removed"]["directions"] == str(mine)
