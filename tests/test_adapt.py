import json

import numpy as np
import pytest
from conftest import write_render

from coverage_benchmark import adapt, config
from coverage_benchmark.formats.base import FormatError
from coverage_benchmark.prepare.adapters.agentic_renders import AgenticRendersAdapter
from coverage_benchmark.prepare.stages import adapt as prepare
from coverage_benchmark.run import compare, summary

SETTINGS = {"offsets": True, "strip": True, "max_directions": 8}


def _blobs(rng, centre, n, d=24, scale=0.05):
    return centre + scale * rng.normal(size=(n, d))


def test_offsets_make_each_category_average_coincide():
    rng = np.random.default_rng(0)
    d = 24
    look = rng.normal(size=d)                                       # what every render shares
    centres = {c: rng.normal(size=d) for c in ("a", "b")}
    P = np.vstack([_blobs(rng, centres[c], 200) for c in "ab"])
    cp = np.array(["a"] * 200 + ["b"] * 200, dtype=object)
    S = np.vstack([_blobs(rng, centres[c] + look + rng.normal(size=d), 30) for c in "ab"])   # plus a per-category shift
    cs = np.array(["a"] * 30 + ["b"] * 30, dtype=object)
    D, how = adapt.fit(S, cs, P, cp, ["a", "b"], SETTINGS)
    assert how["offsets"] == ["a", "b"] and np.allclose(D @ D.T, np.eye(len(D)), atol=1e-8)
    for c in "ab":
        gap = adapt.remove(S[cs == c], D).mean(0) - adapt.remove(P[cp == c], D).mean(0)
        assert np.linalg.norm(gap) < 1e-8, "each category's averages coincide"
    assert how["stripped"] == 0, "after the offsets the classifier finds nothing left"
    D2, how2 = adapt.fit(S, cs, P, cp, ["a", "b"], {**SETTINGS, "offsets": False})
    assert how2["offsets"] == [] and how2["stripped"] >= 1, "without offsets, stripping removes the difference"


def test_folds_are_dealt_within_each_category():
    cats = np.array(["a"] * 7 + ["b"] * 4 + ["n/a"] * 3, dtype=object)
    f = adapt.fold_ids(cats, 2, seed=0)
    for c in ("a", "b", "n/a"):
        counts = np.bincount(f[cats == c], minlength=2)
        assert abs(counts[0] - counts[1]) <= 1


def test_folds_keep_a_group_together():
    cats = np.array(["a"] * 6 + ["b"] * 4, dtype=object)
    groups = ["a0", "a0", "a1", "a1", "a2", "a2", "b0", "b0", "b1", "b1"]
    f = adapt.fold_ids(cats, 2, seed=0, groups=groups)
    for g in set(groups):
        assert len({f[i] for i, x in enumerate(groups) if x == g}) == 1
    assert sorted(np.bincount(f[cats == "b"], minlength=2)) == [2, 2]


def _prepared(tmp_path, name, n, seed, types=("bedroom", "kitchen", "office")):
    src = tmp_path / f"{name}_renders"
    for i in range(n):
        write_render(src / f"house_{i}", "room_0", room_type=types[i % len(types)], seed=seed + i)
    prepare(AgenticRendersAdapter(src), tmp_path / name)
    return tmp_path / name


def _synthetic(tmp_path):
    root = tmp_path / "corpus"
    for i in range(23):
        write_render(root / f"scene_{i}", "room_0", room_type=("bedroom", "kitchen", "sauna")[i % 3] if i < 9
                     else ("bedroom", "kitchen")[i % 2], seed=100 + i)
    return root                                          # 10 bedrooms, 10 kitchens, 3 saunas (no shared category)


def _cfg(tmp_path, *sets):
    return config.load(sets=["run.metrics.k=3", "run.metrics.repeats=2", f"embed.cache.dir={tmp_path / 'cache'}",
                             "preview.projection.method=pca", "run.outputs.previews=false", *sets])


def test_adapted_run_is_the_headline(tmp_path):
    syn = _synthetic(tmp_path)
    ref = _prepared(tmp_path, "ref", 40, 5000)
    pool = _prepared(tmp_path, "pool", 60, 9000)
    out = tmp_path / "out"
    rep = compare(syn, ref, out, _cfg(tmp_path, f"run.adapt.pool={pool}", "run.adapt.min_synthetic=5",
                                      "run.adapt.min_pool=5", "run.outputs.previews=[projection]"), log=lambda *_: None)
    a = rep["adaptation"]
    assert a["centre"]["on"] is False, "DINOv2 is not centred by default"
    assert set(a["offsets"]["categories"]) == {"bedroom", "kitchen"} and a["offsets"]["skipped"] == {}
    assert a["offsets"]["unmapped_synthetic_labels"] == {"sauna": 3}
    assert a["directions"]["cross_fitted"] and len(a["directions"]["folds"]) == 2
    assert set(a["check"]["after"]) == {"bedroom", "kitchen"} and a["pool"]["rows_used"] == 40   # office rows not used
    assert rep["variant"].startswith("adapted: offsets for bedroom, kitchen")
    X = np.load(out / "embeddings" / "synthetic.npz")["X"]
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)
    un = json.loads((out / "unadapted" / "report.json").read_text())
    assert un["adaptation"] is None and (out / "unadapted" / "projection.png").exists()
    assert rep["outputs"]["unadapted"]["coverage"] == un["matched"]["metrics"]["coverage"]
    text = summary(rep)
    assert "adaptation: centring off" in text and "sauna (3)" in text and "secondary output unadapted/" in text

    thin = compare(syn, ref, tmp_path / "thin", _cfg(tmp_path, f"run.adapt.pool={pool}", "run.adapt.min_synthetic=11",
                                                     "run.adapt.folds=1", "run.adapt.strip=false"), log=lambda *_: None)
    t = thin["adaptation"]
    assert t["offsets"]["categories"] == {} and set(t["offsets"]["skipped"]) == {"bedroom", "kitchen"}
    assert "needs 11" in t["offsets"]["skipped"]["bedroom"] and not t["directions"]["cross_fitted"]


def test_pool_where_narrows_the_pool_only(tmp_path):
    syn = _synthetic(tmp_path)
    ref = _prepared(tmp_path, "ref", 40, 5000)
    pool = _prepared(tmp_path, "pool", 60, 9000)
    rep = compare(syn, ref, tmp_path / "out", _cfg(tmp_path, f"run.adapt.pool={pool}", "run.adapt.min_synthetic=5",
                                                   "run.adapt.min_pool=5", "run.adapt.pool_where=label == bedroom"),
                  log=lambda *_: None)
    a = rep["adaptation"]
    assert a["pool"]["rows_by_category"] == {"bedroom": 20} and set(a["offsets"]["categories"]) == {"bedroom"}
    assert "kitchen" in a["offsets"]["skipped"] and rep["reference"]["n"] == 40


def test_pool_must_be_disjoint_from_the_reference_and_exist(tmp_path):
    syn = _synthetic(tmp_path)
    ref = _prepared(tmp_path, "ref", 30, 5000)
    with pytest.raises(FormatError, match="shares 30 images with the reference"):
        compare(syn, ref, tmp_path / "o", _cfg(tmp_path, f"run.adapt.pool={ref}"), log=lambda *_: None)
    with pytest.raises(FileNotFoundError, match="run.adapt.pool=null"):
        compare(syn, ref, tmp_path / "o", _cfg(tmp_path, f"run.adapt.pool={tmp_path / 'missing'}"), log=lambda *_: None)


def test_centring_follows_the_format_and_the_mean_floor_is_scored(tmp_path):
    syn = _synthetic(tmp_path)
    ref = _prepared(tmp_path, "ref", 30, 5000)
    plain = compare(syn, ref, tmp_path / "d", _cfg(tmp_path, "run.adapt.pool=null"), log=lambda *_: None)
    assert plain["adaptation"] is None and not (tmp_path / "d" / "unadapted").exists()
    assert plain["mean_floor"]["kind"] == "near_copies_of_the_reference_mean"
    assert set(plain["mean_floor"]["matched"]) == {"coverage", "density", "precision", "recall"}
    clip = compare(syn, ref, tmp_path / "c", _cfg(tmp_path, "run.adapt.pool=null", "run.formats.rformat=image-manifest-clip"),
                   log=lambda *_: None)
    assert clip["adaptation"]["centre"]["on"] is True and clip["variant"] == "adapted: centred"
    X = np.load(tmp_path / "c" / "embeddings" / "reference.npz")["X"]
    assert np.linalg.norm(X.mean(0)) < 0.3, "centred on the reference mean"
    off = compare(syn, ref, tmp_path / "n", _cfg(tmp_path, "run.adapt.pool=null", "run.adapt.centre=false",
                                                 "run.formats.rformat=image-manifest-clip", "run.metrics.mean_floor=false"),
                  log=lambda *_: None)
    assert off["adaptation"] is None and "mean_floor" not in off


def test_learned_directions_are_removed_after_adaptation(tmp_path):
    from coverage_benchmark.adapt import remove, unit
    syn, ref, pool = _synthetic(tmp_path), _prepared(tmp_path, "ref", 40, 5000), _prepared(tmp_path, "pool", 60, 9000)
    sets = [f"run.adapt.pool={pool}", "run.adapt.min_synthetic=5", "run.adapt.min_pool=5", "run.outputs.unadapted.enabled=false"]
    base = compare(syn, ref, tmp_path / "base", _cfg(tmp_path, *sets), log=lambda *_: None)
    X = np.load(tmp_path / "base" / "embeddings" / "reference.npz")["X"]
    v = np.random.default_rng(3).normal(size=(1, X.shape[1]))
    np.savez(tmp_path / "directions.npz", L=v / np.linalg.norm(v))
    rep = compare(syn, ref, tmp_path / "out", _cfg(tmp_path, *sets, f"run.adapt.learned={tmp_path / 'directions.npz'}"),
                  log=lambda *_: None)
    Y = np.load(tmp_path / "out" / "embeddings" / "reference.npz")["X"]
    L = v / np.linalg.norm(v)
    np.testing.assert_allclose(Y, unit(remove(X.astype(np.float64), L)), atol=1e-5)
    assert np.abs(Y @ L.T).max() < 1e-5
    assert rep["adaptation"]["learned"]["directions"] == 1 and rep["variant"] == base["variant"] + "; 1 learned direction(s) removed"
    assert rep["reference"]["provenance"]["learned"]["file"] == str(tmp_path / "directions.npz")
    np.savez(tmp_path / "wrong.npz", L=np.ones((1, 7)))
    with pytest.raises(ValueError, match="dimension 7"):
        compare(syn, ref, tmp_path / "bad", _cfg(tmp_path, *sets, f"run.adapt.learned={tmp_path / 'wrong.npz'}"),
                log=lambda *_: None)
