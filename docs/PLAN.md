# Coverage benchmark: implementation plan

## Goal

Measure what a synthetic dataset of 3D scenes fails to cover, by comparing it with reference
datasets. Interiors only, to start. The first approach compares images: real photographs of
interiors are abundant, so we measure how well renders of our synthetic scenes cover them.

The system is general over formats:

- A **reference format R** reads one kind of reference dataset directory. It defines an
  embedding and a distance within it; k-NN coverage and diversity are computed with that distance.
- A **synthetic format S** reads one kind of synthetic dataset directory.
- R implements conversions from the S formats it supports into its own space. A comparison
  converts S into R and measures there.

## Architecture

### Formats and the visitor

```python
class SFormat(ABC):
    name: ClassVar[str]
    def __init__(self, root: Path, **opts): ...
    @classmethod
    def validate(cls, root: Path) -> Validation: ...    # ok + reason
    def accept(self, r: RFormat) -> EmbeddingSet: ...   # concrete: return r.visit_<name>(self)

class RFormat(ABC):
    name: ClassVar[str]
    def __init__(self, root: Path, **opts): ...
    @classmethod
    def validate(cls, root: Path) -> Validation: ...
    def embed_reference(self) -> EmbeddingSet: ...
    def distance(self, A, B) -> np.ndarray: ...         # (nA, nB), drives k-NN
    def similarity(self, A, B) -> np.ndarray: ...       # PSD kernel, unit diagonal, drives Vendi
    def kernel_features(self, X) -> np.ndarray | None:  # optional: K = Phi Phi^T, for Vendi on large n
    def visit_<sformat>(self, s) -> EmbeddingSet:       # one per SFormat; raises UnsupportedConversion
```

`EmbeddingSet` holds the vectors, item ids, labels and provenance (formats, embedder id and
revision). Adding an R touches nothing else; adding an S adds one default `visit_` method to
the base R.

The embedding model is an option of R (`--ropt embedder=...`), not part of its identity, because
`validate()` only sees the directory and cannot tell "images + DINOv2" from "images + CLIP".

### Detection

Each side has a registry in detection order, specific formats before generic ones. `auto` (the
default) takes the first format whose `validate()` passes; when none does, every format's reason
is printed. An explicit format still runs `validate()`. An S/R pair without a conversion fails
before any embedding, naming the R formats that do support the S.

### Reference preparation

A reference dataset is prepared once into a common layout, **`image-manifest-v1`**:

- `manifest.csv`: one row per candidate image. Required columns `id`, `path` (relative to the
  source root), `label`, `kept`, `reason`. Every other column is prefixed with the stage that
  wrote it (`places365.io`, `person.max_score`).
- `dataset.json`: `layout`, `source_root`, and one record per stage run (stage kind and name,
  options, model id and revision, predicates, counts, time).

Three stages build it, each its own command:

1. **Adapt** (`prepare <adapter>`, source specific). Reads a raw download and writes every row
   with `kept=1`. Filters nothing; takes its own options.
2. **Annotate** (`annotate <dir> <annotator>`, generic, repeatable). Reads only images and adds
   columns. By default annotates kept rows only (`--all` for every row); rows that already hold
   values from the same model revision are skipped; a different revision needs `--force`.
3. **Filter** (`filter <dir> --where ...`, generic, cheap). `COLUMN OP VALUE` predicates
   (`== != < <= > >= in`), ANDed. Every run recomputes `kept` and `reason` for all rows.
   `reason` lists every predicate a row fails. A predicate naming a missing column is an error; an
   empty value is rejected as `missing <column>`. `--sheets` writes contact sheets of kept and
   rejected samples.

Adapters and annotators register by name, like formats. `image-manifest-dinov2` is the reference
format that reads this layout; a later `image-manifest-clip` reads the same directory. The
reference format reads kept rows only and accepts `--ropt where=...` (same predicate syntax) to
restrict a run without touching the prepared directory.

### Metrics

All computed with R's distance and similarity.

- **k-NN radii**: each reference point's distance to its k-th nearest other reference point (k = 5).
- **Coverage** (Naeem et al. 2020): fraction of reference balls containing a synthetic point.
- **Density**: (1/kM) x number of (synthetic point, reference ball) memberships.
- **Precision / recall** (Kynkaanniemi et al. 2019), from the same distances.
- **Matched sample sizes**: coverage depends on the ratio of sample sizes, so headline metrics
  are averaged over repeated reference subsamples of size n_S (`--ref-sample`, `--repeats`).
- **Ceiling**: the same metrics for a held-out reference sample of size n_S, i.e. what a set
  drawn from the reference distribution scores at this n (about 0.97 coverage for k = 5).
- **Per-label coverage** at matched n, when the reference has labels.
- **Vendi** for synthetic, reference (full and at matched n) and pooled; through the d x d
  covariance when R provides kernel features.
- **Nearest-neighbour summaries**: reference to nearest synthetic, and within each set.

### Outputs (`-o OUT`)

- `report.json`: formats and why they were chosen, n's, k, metrics, provenance.
- `reference_coverage.csv`: per reference item: label, radius, nearest synthetic item, distance,
  covered (full reference). Uncovered rows are the miss set.
- `pca.png`: joint PCA of both sets, reference covered vs missed, synthetic on top.
- `embeddings/{synthetic,reference}.npz`.

Embeddings are cached per image in one file per (dataset directory, embedder) under
`--cache-dir`, never inside dataset directories.

## CLI

```
coverage-bench run SYNTH_DIR REF_DIR [--sformat auto|NAME] [--rformat auto|NAME]
                   [--sopt KEY=VAL ...] [--ropt KEY=VAL ...] [-k 5]
                   [--ref-sample N] [--repeats 10] [--seed 0] -o OUT [--cache-dir DIR]
coverage-bench formats
coverage-bench prepare  <adapter> --src RAW --out DIR [adapter options]
coverage-bench annotate DIR <annotator> [--all] [--force] [--opt KEY=VAL ...]
coverage-bench filter   DIR [--where "COLUMN OP VALUE" ...] [--sheets]
```

## Tracer bullet

Formats:

| Name | Kind | Reads |
|---|---|---|
| `agentic-renders` | S, adapter | agentic-scenes scene dirs: `renders/<view>_<ver>_<engine>__<room>.png` + sidecar JSON. Options `view` (default `corner_eye`), `protocol`; mixed protocol hashes are refused. Label = room type. |
| `image-folder` | S | any tree of images; label = parent folder |
| `image-manifest-dinov2` | R | `image-manifest-v1`; DINOv2-base CLS (pinned revision `f9e44c81`), L2-normalised, cosine |
| `places365` | adapter | Places365-Standard val: label = category, `places365.io` from `IO_places365.txt`; `--per-category`, `--limit`, `--seed` for subsets |
| `person` | annotator | COCO person detector: `person.max_score`, `person.count`, `person.max_area` |

Checks:

- **Parity**: agentic-scenes stock rooms (38) against 3D-FRONT renders (173), both `corner_eye`
  under protocol `fe425cf8`, must reproduce the old `compare-corpora` numbers: Vendi 13.52 /
  24.15 / pooled 27.75; reference-to-nearest-synthetic cosine distance median 0.434, p90 0.570;
  within-reference median 0.282.
- **Ceiling**: reference against itself at matched n gives coverage near 1 - 2^-k.

First test run: agentic-scenes `outputs/corpora` (374 `corner_eye` renders, one protocol) against
a small Places365 val subset (20 per category), filtered to `places365.io == indoor` and
`person.max_score < 0.5`. Coverage is expected to be weak: renders vs photos is a domain gap,
and `corner_eye` (high, pitched 30 degrees down, 90 degrees wide) frames rooms unlike photos.

## Build order

1. Scaffold: `pyproject.toml` (src layout, `coverage-bench` entry point), package, pytest.
2. Metrics with tests: chunked k-NN, coverage / density / precision / recall, Vendi (both paths),
   matched-n subsampling, ceiling.
3. Format base classes, registry, detection, with tests.
4. DINOv2 embedder and cache.
5. Prepare core: layout and stage records, adapter and annotator registries, `filter`, with tests.
6. `agentic-renders` (S and adapter), `image-folder` (S), `image-manifest-dinov2` (R).
7. `run`, CLI, outputs, PCA.
8. Parity check.
9. Places: `places365` adapter, `person` annotator; prepare, filter, annotate, filter; review sheets.
10. First test run.
11. README.

## Status (2026-10-23)

Steps 1-11 done; 43 tests pass.

- **Parity**: exact. Vendi 13.52 / 24.15 / pooled 27.75; reference-to-nearest-synthetic median
  0.434, p90 0.570; within-reference median 0.282. On CPU the vectors are bit-identical to
  agentic-scenes' cached ones; on GPU, cosine >= 0.999998.
- **Places subset**: 7,300 images (20 per category) -> 3,220 indoor -> 1,685 without people
  (1,535 rejected; person scores are bimodal, so the 0.5 threshold is not sensitive).
- **First test run**, `corpora` (374 `corner_eye` renders) vs that subset, k = 5, reference
  subsample 374 x 10:

  | | synthetic | ceiling |
  |---|---|---|
  | coverage | 0.221 +- 0.019 | 0.972 +- 0.012 |
  | density | 0.687 +- 0.186 | 0.986 +- 0.046 |
  | precision | 0.954 +- 0.045 | 0.962 +- 0.013 |
  | recall | 0.001 +- 0.001 | 0.965 +- 0.012 |

  Vendi: synthetic 14.35 vs reference 188.96 at n = 374. The joint PCA separates every render from
  every photo along PC1.

Findings to act on:

- The category-level indoor label lets through close-ups that are not room views (products,
  food, equipment) and some exteriors: the per-image CLIP indoor check is worth doing next.
- At n = 374 the reference balls are wide (median radius 0.72 cosine distance), so precision is
  high by construction; it is not evidence that renders look like photos. Larger synthetic sets
  (the 1,678 loop renders) and reference subsets sharpen the measure.
- Per-label coverage needs a minimum count: labels drawn fewer than about 10 times are noise.

## Deferred

- Calibrating or reducing the render vs photo domain gap; viewpoint matching.
- An S format that renders Infinigen `.blend` scenes itself.
- Sweeps over k; GPU k-NN for references of 100k+ images; the Places train split.
- A per-image indoor check (CLIP zero-shot) if the category-level indoor label proves too coarse.
- Licence: Places is for non-commercial research and education.
