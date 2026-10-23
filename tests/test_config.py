import inspect

import pytest
import yaml

from coverage_benchmark import config
from coverage_benchmark.embedders.clip import ClipEmbedder
from coverage_benchmark.embedders.dinov2 import Dinov2Embedder
from coverage_benchmark.embedders.siglip import SiglipEmbedder
from coverage_benchmark.prepare.annotators.person import PersonAnnotator
from coverage_benchmark.prepare.registry import ADAPTERS


def _keys(d, prefix=()):
    out = set()
    for k, v in d.items():
        out.add(prefix + (k,))
        if isinstance(v, dict) and prefix + (k,) not in config.FREE:
            out |= _keys(v, prefix + (k,))
    return out


@pytest.mark.parametrize("step", config.STEPS)
def test_config_files_list_every_setting(step):
    """Each config/<step>.yaml documents every setting the code defines, and no other."""
    doc = yaml.safe_load((config.CONFIG_DIR / f"{step}.yaml").read_text())
    assert _keys(doc) == _keys(config.DEFAULTS[step])


def test_config_files_match_the_code_defaults():
    assert config.load() == config.validate({s: config.DEFAULTS[s] for s in config.STEPS})


def test_adapter_and_model_settings_match_their_signatures():
    cfg = config.DEFAULTS
    for name, opts in cfg["prepare"]["adapters"].items():
        params = set(inspect.signature(ADAPTERS[name].__init__).parameters) - {"self", "src"}
        assert set(opts) == params, name
    assert set(cfg["prepare"]["annotators"]["person"]) == set(inspect.signature(PersonAnnotator.__init__).parameters) - {"self"}
    assert set(cfg["embed"]["embedders"]["dinov2-base"]) == set(inspect.signature(Dinov2Embedder.__init__).parameters) - {"self"}
    assert set(cfg["embed"]["embedders"]["clip-dfn5b"]) == set(inspect.signature(ClipEmbedder.__init__).parameters) - {"self"}
    assert set(cfg["embed"]["embedders"]["siglip2-so400m"]) == set(inspect.signature(SiglipEmbedder.__init__).parameters) - {"self"}


def test_every_reference_format_has_embedder_settings():
    from coverage_benchmark.formats.registry import RFORMATS
    assert {r.embedder_name for r in RFORMATS} == set(config.DEFAULTS["embed"]["embedders"])


def test_layers_in_order(tmp_path):
    d = tmp_path / "conf"
    d.mkdir()
    (d / "run.yaml").write_text("metrics: {k: 7}\n")
    user = tmp_path / "mine.yaml"
    user.write_text("run: {metrics: {repeats: 3}}\npreview: {projection: {method: pca}}\n")
    cfg = config.load(user, ["run.metrics.repeats=4"], config_dir=d)
    assert cfg["run"]["metrics"]["k"] == 7                  # config dir over code defaults
    assert cfg["run"]["metrics"]["repeats"] == 4            # --set over the user file
    assert cfg["preview"]["projection"]["method"] == "pca"
    assert cfg["run"]["metrics"]["seed"] == 0               # untouched keys keep the defaults


def test_format_options_are_free_keys():
    cfg = config.load(sets=["run.formats.ropt.where=label == bedroom"])
    assert cfg["run"]["formats"]["ropt"] == {"where": "label == bedroom"}


@pytest.mark.parametrize("item,match", [
    ("run.metrics.kk=3", "unknown setting 'run.metrics.kk'"),
    ("nope.k=3", "STEP one of"),
    ("run=3", "STEP one of"),
    ("preview.projection.method=tsne", "must be one of"),
    ("preview.colour.margin_range=[1.5, 2]", "0 < lo < 1 < hi"),
    ("preview.colour.margin_range=wide", "auto or"),
    ("run.metrics.k=0", "integer >= 1"),
    ("preview.sheet.thumb=[256]", r"\[width, height\]"),
    ("preview.projection.pca.components=[2, 2]", "two different component numbers"),
    ("preview.projection.pca.fit_on=synthetic", "must be one of"),
])
def test_invalid_settings(item, match):
    with pytest.raises(config.ConfigError, match=match):
        config.load(sets=[item])


def test_unknown_key_in_a_config_file(tmp_path):
    (tmp_path / "preview.yaml").write_text("projection: {metod: pca}\n")
    with pytest.raises(config.ConfigError, match="preview.yaml: unknown setting 'preview.projection.metod'"):
        config.load(config_dir=tmp_path)
