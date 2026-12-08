import csv
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from test_run import _cfg, _reference

from coverage_benchmark.run import compare
from tools.coverage_eval import cli, evalset, score, server


@pytest.fixture
def run_dir(render_tree, tmp_path):
    out = tmp_path / "run"
    compare(render_tree, _reference(tmp_path), out, _cfg(tmp_path, "run.outputs.previews=false", "run.metrics.decision=full"),
            log=lambda *_: None)                         # full: a mix of covered and uncovered at this size
    return out


def test_a_matched_decision_run_loads_with_its_own_decision(render_tree, tmp_path):
    out = tmp_path / "matched_run"
    compare(render_tree, _reference(tmp_path), out, _cfg(tmp_path, "run.outputs.previews=false"), log=lambda *_: None)
    rep = json.loads((out / "report.json").read_text())
    assert rep["decision"]["rule"] == "matched" and rep["decision"]["k"] > rep["k"]
    es = _load(out)
    rows = {r["id"]: r for r in csv.DictReader(open(out / "reference_coverage.csv"))}
    assert [bool(es.covered[i]) for i in range(len(es.ref_ids))] == [rows[r]["covered"] == "1" for r in es.ref_ids]
    assert all((float(rows[r]["chance"]) >= 0.5) == (rows[r]["covered"] == "1") for r in es.ref_ids)


def _load(run_dir, show=None):
    return evalset.load(run_dir, show, log=lambda *_: None)


def test_neighbours_are_the_runs_own(run_dir):
    es = _load(run_dir, show=4)
    rows = {r["id"]: r for r in csv.DictReader(open(run_dir / "reference_coverage.csv"))}
    assert es.shown.shape == (40, 4)
    for i, ref in enumerate(es.ref_ids):
        assert es.syn_ids[es.shown[i, 0]] == rows[ref]["nearest_synthetic"]
        assert es.covered[i] == (rows[ref]["covered"] == "1")
        assert abs(es.margin[i] - float(rows[ref]["margin"])) < 1e-4
    D = 1 - np.load(run_dir / "embeddings" / "reference.npz")["X"] @ np.load(run_dir / "embeddings" / "synthetic.npz")["X"].T
    assert (np.diff(np.take_along_axis(D, es.shown, 1), axis=1) >= -1e-6).all()      # nearest first
    assert sorted(es.order) == list(range(40)) and es.order == sorted(range(40), key=lambda i: evalset.order_key(es.ref_ids[i]))
    assert all(len(r) == 1 and r[0].exists() for r in es.syn_images) and all(p.exists() for p in es.ref_images)


def test_answers_count_only_for_the_images_shown(run_dir):
    es = _load(run_dir)
    assert es.show == evalset.DEFAULT_SHOW
    first = [es.ref_ids[i] for i in es.queue(3)]
    assert first == [es.ref_ids[i] for i in es.order[:3]]
    es.answer(first[0], "covered", seconds=2.04)
    es.answer(first[1], rating=2)
    es.answer(first[0], rating=1)                       # revised: the last answer counts
    with pytest.raises(evalset.EvalError, match="verdict"):
        es.answer(first[2], "maybe")
    for bad in (0, 6, True, "3"):
        with pytest.raises(evalset.EvalError, match="rating"):
            es.answer(first[2], rating=bad)
    with pytest.raises(evalset.EvalError, match="a rating or a verdict"):
        es.answer(first[2], "covered", rating=4)
    with pytest.raises(evalset.EvalError, match="not a reference photo"):
        es.answer("nope", "covered")

    es = _load(run_dir)                                 # answers survive a restart
    assert {r: evalset.kind(a) for r, a in es.answers().items()} == {first[0]: "1", first[1]: "2"}
    assert es.queue(1) == [es.order[2]]
    assert es.progress()["answered"] == 2 and es.progress()["remaining"] == 38
    lines = [json.loads(x) for x in es.path.read_text().splitlines()]
    assert len(lines) == 3 and lines[0]["seconds"] == 2.0 and lines[0]["run"] == es.fingerprint
    assert lines[0]["shown"] == es.shown_ids(es.row(first[0]))

    lines[1]["shown"] = list(reversed(lines[1]["shown"]))   # an answer about other images (another state of the run)
    es.path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    es = _load(run_dir)
    assert set(es.answers()) == {first[0]} and es.stale() == 1 and es.queue(1) == [es.order[1]]

    with pytest.raises(evalset.EvalError, match="--show 8"):
        _load(run_dir, show=5)


def test_score_counts_against_the_runs_decision(run_dir):
    es = _load(run_dir)
    cov = [r for i, r in enumerate(es.ref_ids) if es.covered[i]]
    unc = [r for i, r in enumerate(es.ref_ids) if not es.covered[i]]
    assert len(cov) >= 2 and len(unc) >= 4
    for r in unc[:3]:
        es.answer(r, "uncovered")                       # run agrees
    es.answer(cov[0], "uncovered")                      # missed
    es.answer(unc[3], "covered")                        # false alarm
    es.answer(cov[1], "covered")
    es.answer(es.ref_ids[0] if es.ref_ids[0] not in cov[:2] + unc[:4] else es.ref_ids[-1], "unsure")
    s = score.score(es)
    assert s["by_answer"]["uncovered"] == 4 and s["by_answer"]["3"] == 1
    assert s["confusion"] == {"person uncovered, run uncovered": 3, "person uncovered, run covered": 1,
                              "person covered, run uncovered": 1, "person covered, run covered": 1}
    assert s["recall"]["value"] == 0.75 and s["precision"]["value"] == 0.75 and s["agreement"]["value"] == 4 / 6
    assert s["recall"]["low"] < 0.75 < s["recall"]["high"] and s["target_met"] == "not decided yet"
    assert [m["ref"] for m in s["missed"]] == [cov[0]] and [m["ref"] for m in s["false_alarms"]] == [unc[3]]
    assert "recall of uncovered photos:     0.750 (3/4" in score.text(s)
    lo, hi = score.wilson(200, 200)
    assert hi == 1.0 and 0.98 < lo < 0.99


def test_mean_rows_show_every_render_of_the_scene(scene_corpus, tmp_path):
    out = tmp_path / "run"
    cfg = _cfg(tmp_path, "run.outputs.previews=false", "run.metrics.k=2")
    cfg["run"]["formats"]["sopt"].update({"views": "center,corner", "aggregate": "mean"})
    compare(scene_corpus, _reference(tmp_path), out, cfg, log=lambda *_: None)
    es = _load(out, show=2)
    assert es.syn_ids[0] == "bedroom__local-assets/0000" and [len(r) for r in es.syn_images] == [6, 6, 6, 6]
    assert [p.stem for p in es.syn_images[0]] == ["center_a", "center_b", "ne_upper", "nw_lower", "se_lower", "sw_upper"]
    ref = es.ref_ids[es.order[0]]
    rec = es.answer(ref, rating=5, match=(1, 3))          # the 4th render of the 2nd scene shown
    assert rec["match"] == es.shown_ids(es.order[0])[1] and rec["match_render"] == 3
    assert es.match(es.order[0], rec) == (1, 3)
    with pytest.raises(evalset.EvalError, match="not one of the images shown"):
        es.answer(ref, rating=5, match=(1, 6))


def test_relative_image_paths_follow_the_runs_directory(tmp_path):
    side = {"dir": str(tmp_path / "corpus"), "provenance": {"source": {"root": "../elsewhere/corpus"}}}
    assert evalset._resolve("../elsewhere/corpus/a/b.png", side) == tmp_path / "corpus" / "a" / "b.png"
    assert evalset._resolve("/abs/c.png", side).as_posix() == "/abs/c.png"


def test_page_never_carries_the_runs_decision(run_dir):
    es = _load(run_dir, show=3)
    srv = server.make_servers(es, "127.0.0.1", 0)[0]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(base + path) as r:
            return r.read(), r.headers["Content-Type"]

    def post(obj):
        req = urllib.request.Request(base + "/api/answer", json.dumps(obj).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    try:
        assert b"Does the synthetic set cover this photo?" in get("/")[0]
        queue = json.loads(get("/api/queue?n=2")[0])
        assert [q["ref"] for q in queue] == [es.ref_ids[i] for i in es.order[:2]]
        q = queue[0]
        assert set(q) == {"ref", "position", "image", "tiles", "answer", "match"} and len(q["tiles"]) == 3 and q["position"] == 1
        text = json.dumps(queue) + get("/api/state")[0].decode()
        assert not any(s in text for s in ("margin", "distance", "radius", es.syn_ids[0], "bedroom", "kitchen"))
        body, ctype = get(q["image"] + "?size=main")
        assert ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
        assert get(q["tiles"][2][0] + "?size=tile")[1] == "image/jpeg"
        with pytest.raises(urllib.error.HTTPError, match="404"):
            get("/img/other-run/r/0")
        state = post({"ref": q["ref"], "rating": 4, "seconds": 1.5})
        assert state["answered"] == 1 and state["by_answer"]["4"] == 1 and state["scale"] == "rating"
        assert post({"ref": q["ref"], "rating": 2})["by_answer"] == {**state["by_answer"], "4": 0, "2": 1}
        assert json.loads(get("/api/queue?n=1")[0])[0]["ref"] == queue[1]["ref"]
        assert json.loads(get("/api/history")[0]) == [{"ref": q["ref"], "answer": "2"}]
        assert json.loads(get(f"/api/item?ref={q['ref']}")[0])["answer"] == "2"
        with pytest.raises(urllib.error.HTTPError, match="400"):
            post({"ref": q["ref"], "verdict": "covered?"})
        with pytest.raises(urllib.error.HTTPError, match="400"):
            post({"ref": q["ref"], "rating": 9})
    finally:
        srv.shutdown()
        srv.server_close()
    assert len(es.path.read_text().splitlines()) == 2
    with pytest.raises(ValueError, match="scale"):
        server.make_servers(es, "127.0.0.1", 0, scale="stars")


def test_cli_scores_and_rejects_a_directory_without_a_run(run_dir, tmp_path, capsys):
    assert cli.main(["--run", str(run_dir), "--score"]) == 0
    assert "recall of uncovered photos" in capsys.readouterr().out
    assert cli.main(["--run", str(tmp_path), "--score"]) == 2
    assert "no report.json" in capsys.readouterr().err


def test_localhost_is_served_on_every_loopback_address(run_dir):
    import socket
    es = _load(run_dir, show=2)
    families = {fam for fam, *_ in socket.getaddrinfo("localhost", 0, type=socket.SOCK_STREAM)}
    servers = server.make_servers(es, "localhost", 0)
    try:
        assert {s.address_family for s in servers} <= families and len(servers) >= 1
        assert len({s.server_address[1] for s in servers}) == 1          # one port for all
        for s in servers:
            threading.Thread(target=s.serve_forever, daemon=True).start()
            host = s.server_address[0]
            with urllib.request.urlopen(f"http://{f'[{host}]' if ':' in host else host}:{s.server_address[1]}/api/state") as r:
                assert json.loads(r.read())["total"] == 40
        assert server.url(servers, "localhost") == f"http://localhost:{servers[0].server_address[1]}/"
    finally:
        for s in servers:
            s.shutdown()
            s.server_close()


def test_ratings_and_earlier_verdicts_score_together(run_dir):
    es = _load(run_dir)
    cov = [r for i, r in enumerate(es.ref_ids) if es.covered[i]]
    unc = [r for i, r in enumerate(es.ref_ids) if not es.covered[i]]
    es.answer(unc[0], rating=1)                         # uncovered, run agrees
    es.answer(unc[1], rating=2)
    es.answer(unc[2], "uncovered")                      # the earlier scale, read the same way
    es.answer(cov[0], rating=2)                         # missed
    es.answer(cov[1], "uncovered")                      # missed, earlier scale
    es.answer(unc[3], rating=4)                         # false alarm
    es.answer(cov[2] if len(cov) > 2 else unc[6], rating=5)
    es.answer(unc[4], rating=3)                         # neutral: left out
    es.answer(unc[5], "unsure")                         # unsure is 3: left out
    es.answer(es.ref_ids[es.order[0]] if es.ref_ids[es.order[0]] not in cov[:3] + unc[:7] else unc[7], "not_a_room_view")
    assert [evalset.side({"rating": r}) for r in evalset.RATINGS] == ["uncovered", "uncovered", None, "covered", "covered"]
    assert evalset.rating({"verdict": "unsure"}) == 3 and evalset.side({"verdict": "not_a_room_view"}) is None

    s = score.score(_load(run_dir))                     # read back from the file
    c = s["confusion"]
    assert c["person uncovered, run uncovered"] == 3 and c["person uncovered, run covered"] == 2
    assert c["person covered, run uncovered"] == 1 and s["recall"]["value"] == 0.6
    assert s["by_answer"]["3"] == 2 and s["by_answer"]["not_a_room_view"] == 1
    assert s["by_rating"]["3"] == {"run uncovered": 2, "run covered": 0}
    assert [m["answer"] for m in s["missed"]] == ["uncovered (earlier scale)", "2"]   # lowest first (earlier uncovered as 1.5)
    assert "3 (neutral, unsure)" in score.text(s)


def test_answers_file_must_hold_answers(run_dir):
    path = run_dir / evalset.EVAL_DIR / evalset.ANSWERS
    path.parent.mkdir()
    path.write_text(json.dumps({"ref": "a", "shown": [], "rating": 7}) + "\n")
    with pytest.raises(evalset.EvalError, match="rating"):
        _load(run_dir)


def test_scores_move_only_every_k_answers(run_dir):
    es = _load(run_dir)
    respond = server.app(es, score_every=10)

    def scores():
        code, ctype, body, _ = respond("GET", "/api/scores")
        assert code == 200 and ctype == "application/json"
        return json.loads(body)

    first = scores()
    assert first["at"] == 0 and first["recall"] is None and first["next"] == 10
    refs = [es.ref_ids[i] for i in es.order]
    for n, r in enumerate(refs[:9]):
        respond("POST", "/api/answer", json.dumps({"ref": r, "rating": 1 + n % 5}).encode())
    assert scores()["at"] == 0                                   # 9 answers: nothing yet
    respond("POST", "/api/answer", json.dumps({"ref": refs[9], "rating": 1}).encode())
    at10 = scores()
    assert at10["at"] == 10 and at10["next"] == 20 and at10["recall"]["n"] == len(
        [r for r in refs[:10] if evalset.side(es.answers()[r]) == "uncovered"])
    respond("POST", "/api/answer", json.dumps({"ref": refs[0], "rating": 5}).encode())   # a revision
    respond("POST", "/api/answer", json.dumps({"ref": refs[10], "rating": 1}).encode())  # an 11th answer
    assert scores() == {**at10, "answered": 11}                  # neither moves the scores
    for r in refs[11:20]:
        respond("POST", "/api/answer", json.dumps({"ref": r, "rating": 2}).encode())
    at20 = scores()
    assert at20["at"] == 20 and at20["next"] == 30
    assert at20["recall"] == score.score(es)["recall"]           # caught up with every answer, revision included
    assert server.score.snapshot(_load(run_dir), 10) == at20     # the same after a restart: replayed from the file
    assert respond("GET", "/api/state")[2].count(b"score_every") == 1
    assert respond("POST", "/api/answer", b"not json")[0] == 400


def test_history_follows_answer_order_within_a_second(run_dir):
    es = _load(run_dir)
    respond = server.app(es)
    refs = [es.ref_ids[i] for i in es.order[:4]]
    for r, n in zip(refs, (3, 1, 4, 2)):                         # all within one second
        respond("POST", "/api/answer", json.dumps({"ref": r, "rating": n}).encode())
    respond("POST", "/api/answer", json.dumps({"ref": refs[0], "rating": 5}).encode())   # revising the first
    hist = json.loads(respond("GET", "/api/history")[2])
    assert hist == [{"ref": refs[0], "answer": "5"}, {"ref": refs[3], "answer": "2"},
                    {"ref": refs[2], "answer": "4"}, {"ref": refs[1], "answer": "1"}]


def test_matching_image_is_kept_with_any_answer(run_dir):
    es = _load(run_dir, show=3)
    respond = server.app(es)

    def call(method, path, obj=None):
        code, _, body, _ = respond(method, path, json.dumps(obj).encode() if obj is not None else b"")
        return code, json.loads(body) if code == 200 else body.decode()

    assert call("GET", "/api/state")[1]["match"] is True
    first, second, third = (es.ref_ids[i] for i in es.order[:3])
    assert call("GET", f"/api/item?ref={first}")[1]["match"] is None
    # picked, then answered uncovered: still kept
    assert call("POST", "/api/answer", {"ref": first, "rating": 2, "match": [1, 0]})[0] == 200
    rec = es.records[-1]
    assert rec["match"] == es.shown_ids(es.order[0])[1] and "match_render" not in rec
    assert call("GET", f"/api/item?ref={first}")[1]["match"] == [1, 0]
    # covered with the 3rd image shown as the match; covered with none picked
    call("POST", "/api/answer", {"ref": second, "rating": 4, "match": [2, 0]})
    call("POST", "/api/answer", {"ref": third, "rating": 5})
    assert "match" not in es.records[-1] and call("GET", f"/api/item?ref={third}")[1]["match"] is None
    for bad in ([3, 0], [0, 1], [-1, 0], "1", [True, 0], [0]):
        code, msg = call("POST", "/api/answer", {"ref": third, "rating": 5, "match": bad})
        assert code == 400 and "match" in msg, bad
    assert len(es.records) == 3

    m = score.score(es)["matches"]
    assert m == {"picked": 2, "covered_picked": 1, "covered": 2, "place": {3: 1}}
    assert "matching image picked for 2 answers, 1 of the 2 judged covered" in score.text(score.score(es))

    # a match must be one of the images the line says were shown
    lines = es.path.read_text().splitlines()
    broken = json.loads(lines[0]) | {"match": "not-shown"}
    es.path.write_text("\n".join([json.dumps(broken)] + lines[1:]) + "\n")
    with pytest.raises(evalset.EvalError, match="matching image"):
        _load(run_dir, show=3)
