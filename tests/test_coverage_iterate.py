import json

import numpy as np
import pytest
from test_adapt import _cfg, _prepared, _synthetic

from coverage_benchmark.adapt import unit
from coverage_benchmark.run import compare
from tools.coverage_eval import directions, evalset, iterate, iterate_cli, server, space

SETS = ["reference.size=30", "synthetic.size=6", "synthetic.candidates=3", "batch=4", "show=3",
        "train.min_answers=6", "train.min_each=2", "train.resamples=20"]


@pytest.fixture
def adapted_run(tmp_path):
    out = tmp_path / "run"
    compare(_synthetic(tmp_path), _prepared(tmp_path, "ref", 40, 5000), out,
            _cfg(tmp_path, f"run.adapt.pool={_prepared(tmp_path, 'pool', 150, 9000)}", "run.adapt.min_synthetic=5",
                 "run.adapt.min_pool=5"), log=lambda *_: None)
    return out


def _call(respond, method, path, obj=None):
    code, _, body, _ = respond(method, path, json.dumps(obj).encode() if obj is not None else b"")
    return code, json.loads(body) if code == 200 else body.decode()


def _answer_batch(respond, rate):
    """Answer every photo the page is asked about until the batch ends; `rate(item)` -> rating."""
    n = 0
    while True:
        q = _call(respond, "GET", "/api/queue?n=1")[1]
        if not q or n and q[0]["position"] == 1:
            return n
        assert _call(respond, "POST", "/api/answer", {"ref": q[0]["ref"], "rating": rate(q[0])})[0] == 200
        n += 1
        st = _call(respond, "GET", "/api/state")[1]["iteration"]
        if st["batch"]["answered"] == st["batch"]["size"]:
            return n


def test_the_runs_space_is_recovered_from_its_reference_rows(adapted_run):
    rep = json.loads((adapted_run / "report.json").read_text())
    s = space.recover(adapted_run, rep, log=lambda *_: None)
    assert len(s.D) == rep["reference"]["provenance"]["adaptation"]["directions"] >= 1 and s.error < 1e-5
    raw = np.load(adapted_run / "unadapted" / "embeddings" / "reference.npz")["X"]
    assert np.allclose(s.apply(raw), np.load(adapted_run / "embeddings" / "reference.npz")["X"], atol=1e-5)
    np.testing.assert_allclose(s.D @ s.D.T, np.eye(len(s.D)), atol=1e-8)


def test_a_planted_direction_is_found_and_noise_is_not():
    rng = np.random.default_rng(0)
    d, nuis = 96, np.eye(96)[0]
    content = rng.normal(size=(12, d))
    content[:, 0] = 0

    def photo(c):
        v = content[c] * 0.6 + nuis * rng.normal() + rng.normal(size=d) * 0.08
        return v / np.linalg.norm(v)
    cov = np.array([photo(c) - photo(c) for c in rng.integers(0, 12, 15)])
    unc = np.array([photo(c) - photo((c + 1 + rng.integers(0, 11)) % 12) for c in rng.integers(0, 12, 25)])
    f = directions.fit(cov, unc, dim=d)
    assert len(f.directions) == 1 and abs(f.directions[0] @ nuis) > 0.75
    assert directions.share_along(cov, f.directions) > 0.4 and directions.share_along(unc, f.directions) < 0.05
    # pure noise: nothing is stable enough
    noise = directions.fit(rng.normal(size=(15, d)), rng.normal(size=(25, d)), dim=d)
    assert not len(noise.directions)
    from sklearn.covariance import ledoit_wolf_shrinkage
    X = rng.normal(size=(20, 50)) * np.linspace(2, 0.1, 50)
    assert directions.lw_shrinkage(X, 50) == pytest.approx(ledoit_wolf_shrinkage(X, assume_centered=True))


def test_rounds_train_test_and_resume(adapted_run, monkeypatch):
    it = iterate.Iteration(adapted_run, "t", SETS, log=lambda *_: None)
    d = it.dir
    assert {p.name for p in d.iterdir()} == {"settings.yaml", "space.npz", "photos.npz", "sets.json", "state.json",
                                             "round_00"}
    sets = json.loads((d / "sets.json").read_text())
    assert len(sets["reference"]) == 30 and len(sets["test"]) == 9 and set(sets["train"]) | set(sets["test"]) == set(sets["reference"])
    cands = {i for v in sets["candidates"].values() for i in v}
    assert not cands & set(sets["reference"]) and sum(sets["quota"].values()) == 6
    rep = json.loads((adapted_run / "report.json").read_text())
    run_ref = {str(evalset._resolve(p, rep["reference"]))
               for p in np.load(adapted_run / "embeddings" / "reference.npz")["sources"].tolist()}
    assert len(it.images) == 30 + len(cands) and not {str(p) for p in it.images} & run_ref
    assert "*" in sets["quota"], "the run's unmapped synthetic rows are drawn from other categories"

    respond = server.app(it, "rating", 3)
    st = _call(respond, "GET", "/api/state")[1]
    assert st["iteration"]["mode"] == "train" and st["iteration"]["round"] == 0 and st["match"] is True
    first = _call(respond, "GET", "/api/queue?n=3")[1]
    assert len(first) == 3 and len(first[0]["tiles"]) == 3
    text = json.dumps(first) + json.dumps(st)
    assert set(first[0]) == {"ref", "position", "image", "tiles", "answer", "match"}
    assert not any(w in text for w in ("margin", "radius", "distance"))

    # a train request before there are enough answers does nothing
    code, out = _call(respond, "POST", "/api/train", {})
    assert code == 200 and not out["ok"] and "Not enough answers" in out["message"]
    by_label = lambda item: 5 if it.labels[it.row[item["ref"]]] == it.labels[it.row[it.es.shown_ids(it.es.row(item["ref"]))[0]]] else 1  # noqa: E731
    for _ in range(3):
        assert _answer_batch(respond, by_label) == 4
    batches = [json.loads(line) for line in (d / "round_00" / "train_batches.jsonl").read_text().splitlines()]
    assert len(batches) == 3 and len({p for b in batches for p in b["photos"]}) == 12
    assert all(p in sets["train"] for b in batches for p in b["photos"])
    # a batch mixes photos of the stand-ins' categories and others (and, hidden, covered and not)
    assert {it.cats[it.row[p]] in sets["quota"] for p in batches[0]["photos"]} == {True, False}
    rec = json.loads((d / "round_00" / "train_answers.jsonl").read_text().splitlines()[0])
    assert rec["batch"] == 0 and len(rec["shown"]) == 3

    # round 0's test (the baseline), then back to training
    assert _call(respond, "POST", "/api/mode", {"mode": "test"})[1]["ok"]
    assert _call(respond, "POST", "/api/train", {})[1]["ok"] is False
    assert _answer_batch(respond, by_label) == 4
    baseline = [json.loads(line) for line in (d / "round_00" / "test_answers.jsonl").read_text().splitlines()]
    assert _call(respond, "POST", "/api/mode", {"mode": "train"})[1]["ok"]
    assert it.es.answers() and all(p in sets["train"] for p in it.es.answers())

    # training: the fit is replaced by one fixed direction so the round always moves
    rng = np.random.default_rng(1)
    v = rng.normal(size=it.raw.shape[1])
    v -= it.space.D.T @ (it.space.D @ v)
    planted = directions.Fit((v / np.linalg.norm(v))[None], [{"gap": 0.2, "ratio": 3.0, "stability": 0.9, "kept": True}], {})
    n = it._sides(it.es.answers())
    if min(n["covered"], n["uncovered"]) < 2:
        pytest.skip("the fake embedder gave one-sided answers")
    monkeypatch.setattr(directions, "fit", lambda *a, **k: planted)
    out = _call(respond, "POST", "/api/train", {})[1]
    assert out["ok"] and out["trained"]["next_round"] == 1 and out["trained"]["kept"] == 1
    st = _call(respond, "GET", "/api/state")[1]["iteration"]
    assert st["round"] == 1 and st["mode"] == "prompt" and st["made_by"]["kept"] == 1 and st["directions"] == 1
    assert _call(respond, "GET", "/api/queue?n=1")[1] == []
    L = it.learned(1)
    assert np.abs(L @ it.space.D.T).max() < 1e-8
    X = it.vectors(1)
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5) and np.abs(X @ L.T).max() < 1e-5

    # the test, in round 1's space: round 0's answers count where round 1 shows the same images
    assert _call(respond, "POST", "/api/mode", {"mode": "test"})[1]["ok"]
    es1 = it.es
    same = {r["ref"] for r in baseline if r["shown"] == es1.shown_ids(es1.row(r["ref"]))}
    assert set(es1.answers()) == same and es1.stale() == 4 - len(same)
    _answer_batch(respond, by_label)
    tests = [json.loads(line) for line in (d / "test_batches.jsonl").read_text().splitlines()]
    assert tests[0]["photos"] == sets["test"][:4] and len(it.es.answers()) == 4
    assert len((d / "round_01" / "test_answers.jsonl").read_text().splitlines()) == 4 - len(same)
    sc = _call(respond, "GET", "/api/scores")[1]
    assert sc["round"] == 1 and sc["at"] == 3 and {"value", "k", "n"} <= set(sc["recall"])
    assert [r["round"] for r in sc["rounds"]] == [0] and sc["rounds"][0]["at"] == 3
    # round 0 is scored on round 1's answers too, wherever round 0 shows the same images
    es0 = it._evalset(0, "test")
    given = baseline + [json.loads(line) for line in (d / "round_01" / "test_answers.jsonl").read_text().splitlines()]
    assert set(es0.answers()) == {r["ref"] for r in given if r["shown"] == es0.shown_ids(es0.row(r["ref"]))}
    assert len(es0.answers()) >= 4 and sc["rounds"][0]["answered"] == len(es0.answers())

    # the next round asks photos not asked in round 0
    assert _call(respond, "POST", "/api/mode", {"mode": "train"})[1]["ok"]
    _answer_batch(respond, by_label)
    r1 = [json.loads(line) for line in (d / "round_01" / "train_batches.jsonl").read_text().splitlines()]
    assert not set(r1[0]["photos"]) & {p for b in batches for p in b["photos"]}
    assert _call(respond, "POST", "/api/mode", {"mode": "nonsense"})[0] == 400

    # resume: same round and mode; the fixed settings stay
    again = iterate.Iteration(adapted_run, "t", log=lambda *_: None)
    assert again.round == 1 and again.mode == "train" and len(again.es.answers()) == 4
    with pytest.raises(evalset.EvalError, match="its own batch"):
        iterate.Iteration(adapted_run, "t", ["batch=5"], log=lambda *_: None)
    assert "round 1: 1 direction(s)" in again.status()

    # export: the run measured again in round 1's space, scored by coverage-eval as any run
    out = again.export(1)
    es = evalset.load(out, log=lambda *_: None)
    assert len(es.ref_ids) == 40 and json.loads((out / "report.json").read_text())["iteration"]["round"] == 1
    S = np.load(out / "embeddings" / "synthetic.npz")["X"]
    assert np.abs(S @ L.T).max() < 1e-5
    with pytest.raises(evalset.EvalError, match="exists"):
        again.export(1)


def test_the_cli_reports_and_refuses(adapted_run, tmp_path, capsys):
    assert iterate_cli.main(["--run", str(adapted_run), "--name", "c", *[a for s in SETS for a in ("--set", s)],
                             "--status"]) == 0
    assert "round 0: 0 direction(s); 0 training answers" in capsys.readouterr().out
    assert iterate_cli.main(["--run", str(adapted_run), "--name", "c", "--train"]) == 1
    assert "Not enough answers" in capsys.readouterr().out
    assert iterate_cli.main(["--run", str(tmp_path), "--status"]) == 2
    with pytest.raises(Exception, match="reference.draw"):
        iterate.settings(["reference.draw=mixed"])


def test_unit_vectors_stay_unit():
    X = unit(np.random.default_rng(0).normal(size=(5, 8)))
    s = space.RunSpace(None, np.zeros((0, 8)))
    assert np.allclose(s.apply(X), X, atol=1e-6)


def test_stand_in_count_changes_for_new_batches_only(adapted_run):
    it = iterate.Iteration(adapted_run, "s", SETS, log=lambda *_: None)
    it.queue(1)
    smaller = iterate.Iteration(adapted_run, "s", ["synthetic.size=4"], log=lambda *_: None)
    assert sum(smaller.quota.values()) == 4 and len(smaller.es.syn_ids) >= 3
    for i in smaller.es.queue(10):
        smaller.es.answer(smaller.es.ref_ids[i], rating=3)
    smaller.queue(1)
    sizes = [len(b["synthetic"]) for b in smaller._batches(0, "train")]
    assert sizes == [6, 4]
    again = iterate.Iteration(adapted_run, "s", log=lambda *_: None)      # kept from then on
    assert again.settings["synthetic"]["size"] == 4
    with pytest.raises(evalset.EvalError, match="more stand-ins"):
        iterate.Iteration(adapted_run, "s", ["synthetic.size=40"], log=lambda *_: None)


def test_training_batches_follow_the_answers_towards_half_covered(adapted_run):
    it = iterate.Iteration(adapted_run, "b", SETS, log=lambda *_: None)
    assert it._inside_share() == 0.5
    # photos of the stand-ins' categories always covered, others half: draw fewer of the first
    for _ in range(3):
        for i in it.queue(10):
            ref = it.es.ref_ids[i]
            inside = it._inside(ref)
            it.es.answer(ref, rating=5 if inside or len(it.es.answers()) % 2 else 1)
        it.queue(1)
    share = it._inside_share()
    assert share < 0.5
    last = it._batches(0, "train")[-1]
    assert last["inside_share"] == round(share, 3)
    outside_left = [p for p in it.train_ids if not it._inside(p)
                    and p not in {q for b in it._batches(0, "train")[:-1] for q in b["photos"]}]
    if len(outside_left) >= 4:
        assert sum(it._inside(p) for p in last["photos"]) == round(4 * share)
