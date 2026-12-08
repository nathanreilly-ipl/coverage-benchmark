import csv
import json

import numpy as np
import pytest
from test_adapt import _cfg, _prepared, _synthetic

from coverage_benchmark import cli
from coverage_benchmark.ablate import AblationError, ablate
from coverage_benchmark.run import compare


@pytest.fixture
def adapted_run(tmp_path):
    out = tmp_path / "run"
    compare(_synthetic(tmp_path), _prepared(tmp_path, "ref", 40, 5000), out,
            _cfg(tmp_path, f"run.adapt.pool={_prepared(tmp_path, 'pool', 150, 9000)}", "run.adapt.min_synthetic=5",
                 "run.adapt.min_pool=5"), log=lambda *_: None)
    return out


def _covered(run_dir) -> dict[str, bool]:
    with open(run_dir / "reference_coverage.csv", newline="") as fh:
        return {r["id"]: r["covered"] == "1" for r in csv.DictReader(fh)}


def z_ids(run_dir):
    return np.load(run_dir / "embeddings" / "reference.npz")["ids"].tolist()


def z_cats(run_dir):
    return np.load(run_dir / "embeddings" / "reference.npz")["categories"].tolist()


def test_each_category_is_removed_in_the_runs_own_space(adapted_run):
    s = ablate(adapted_run, sets=["run.outputs.previews=[sheet]"], controls=3, log=lambda *_: None)
    rep = json.loads((adapted_run / "report.json").read_text())
    assert list(s["ablations"]) == ["bedroom", "kitchen"]          # saunas have no shared category: not ablated
    z = np.load(adapted_run / "embeddings" / "synthetic.npz")
    run_cov = _covered(adapted_run)
    for c, a in s["ablations"].items():
        d = adapted_run / "ablation" / a["dir"]
        sub = json.loads((d / "report.json").read_text())
        keep = z["categories"] != c
        assert a["removed"] == int((~keep).sum()) == 10 and sub["synthetic"]["n"] == len(z["X"]) - 10
        assert np.array_equal(np.load(d / "embeddings" / "synthetic.npz")["X"], z["X"][keep]), "vectors are the run's"
        assert sub["matched"]["ref_sample"] == rep["matched"]["ref_sample"]
        cov = _covered(d)
        assert all(run_cov[i] or not cov[i] for i in cov), "removing synthetic rows never covers a reference row"
        assert sub["matched"]["metrics"]["coverage"]["mean"] <= rep["matched"]["metrics"]["coverage"]["mean"]
        assert a["covered"][c] == sum(cov[i] for i, cat in zip(z_ids(adapted_run), z_cats(adapted_run)) if cat == c)
        assert sub["ablation"]["without_category"] == c and c in sub["variant"]
        assert (d / "coverage_sheet.jpg").exists() and sub["config"]["preview"]["sheet"]["coverage"]["focus"] == [c]
        assert a["control"]["matched"] <= rep["matched"]["metrics"]["coverage"]["mean"] + 1e-9
    assert (adapted_run / "ablation" / "ablation.png").exists()
    with pytest.raises(AblationError, match="exists"):
        ablate(adapted_run, log=lambda *_: None)


def test_the_cli_ablates_named_categories_and_refuses_unknown_ones(adapted_run, capsys):
    assert cli.main(["ablate", str(adapted_run), "--category", "sauna"]) == 2
    assert "no synthetic rows of ['sauna']" in capsys.readouterr().err
    assert cli.main(["ablate", str(adapted_run), "--category", "kitchen", "--controls", "0",
                     "--set", "run.outputs.previews=false"]) == 0
    out = capsys.readouterr().out
    assert "without kitchen:" in out and "without bedroom" not in out
    assert [p.name for p in (adapted_run / "ablation").glob("without_*")] == ["without_kitchen"]
