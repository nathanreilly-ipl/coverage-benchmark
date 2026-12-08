# Coverage benchmark: implementation plan

## Problem statement (2026-11-23)

**End goal.** From a synthetic set alone, tell which kind of data to add to it to lower the downstream
model's loss the most, either overall or for specific types of scenes.

**Setup.**

- **D** is the domain of the data: the scenes themselves, or in the current isolated case, images of
  scenes. The synthetic set and the reference set both live in D.
- **T** is an embedding space, for example DINOv2, with a mapping f: D → T.

**What we want.** A predictor that takes the distribution of a synthetic set in T and predicts the
relative loss at inference over T: for any location in T, how its loss would compare with other
locations in T, given that synthetic set.

**Why that is useful.** The assumption is that T corresponds to aspects of the data we can make
decisions on, so we can choose where in T to add or remove synthetic data. DINOv2 likely has a region
that roughly corresponds to living rooms. If the predictor says more synthetic data in that region
lowers overall loss, then adding living rooms will likely lower overall loss.

**The embedding sets the ceiling.**

- If the embedding holds information unrelated to what drives training, the predictor can do no
  better than chance. An embedding that is the colour of the 50th pixel says almost nothing about how
  synthetic scenes inform inference.
- An ideal embedding encodes the dimensions of an image that matter to inference, and so lets a
  predictor do well.
- We judge an embedding by the accuracy a predictor reaches with it.

**How loss is measured so far.** The downstream model is stood in for by a proxy model
(`docs/research/proxy-ground-truth.md`). "Relative" loss is taken as the gap to a floor: the loss
after training on reference data spanning the whole domain at the same budget (agreed 2026-11-20).
Tests and results are logged in `docs/research/proxy-model-logs.md`.

The sections below describe the image-comparison benchmark that was built first.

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

- `report.json`: formats and why they were chosen, n's, k, metrics, settings, provenance.
- `config.yaml`: the settings resolved for the run.
- `reference_coverage.csv`: per reference item: label, radius, nearest synthetic item, distance,
  margin, covered (full reference). Uncovered rows are the miss set.
- `closest_pairs.csv`: closest synthetic/reference pairs, greedy by distance, no item used twice.
- `embeddings/{synthetic,reference}.npz`: vectors, ids, labels, source files.
- Previews, drawn from the files above (`preview/`; `coverage-bench preview RUN_DIR` redraws them):
  `projection.png` (PCA, fitted on both sets or the reference, any two components; or UMAP with a
  chosen metric; drawn as category washes, as points coloured by margin = nearest-synthetic distance /
  radius on a diverging log scale around 1, or as a reference density field), `decision.png` (radius
  vs nearest-synthetic distance with y = x: the coverage decision without projection), and
  `coverage_sheet.jpg` (uncovered areas with examples, then covered pairs, each on the projection) or
  `comparison_sheet.jpg` (random samples, then the closest pairs).

Embeddings are cached per image in one file per (dataset directory, embedder) under
`--cache-dir`, never inside dataset directories.

### Settings

`config/<step>.yaml` for prepare, embed, run and preview, layered over the code defaults in
`config.py` (which define which settings exist), then `--config FILE`, `--set STEP.KEY=VALUE` and
flags. Unknown keys are errors; a test keeps the YAML files listing exactly the code's settings.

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
| `image-manifest-clip` | R | the same layout; DFN5B CLIP ViT-H/14 at 378 px through OpenCLIP (pinned `01b771ed`), projected image embedding, L2-normalised, cosine |
| `image-manifest-siglip` | R | the same layout; SigLIP 2 So400m/14 at 384 px through transformers (pinned `e8e48729`), attention-pooled image embedding, L2-normalised, cosine |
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

Steps 1-11 done, plus settings files (`config/`), the three post-run previews, CLIP and SigLIP
reference formats, and domain-direction removal (in any space, also as a secondary output of every
run), and shared room categories (`config/categories.yaml`); 89 tests pass. Open work beyond
this plan: [BACKLOG.md](BACKLOG.md).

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
- **The same run in CLIP and SigLIP space** (`--rformat image-manifest-clip`, `image-manifest-siglip`):

  | | DINOv2 | CLIP | SigLIP 2 |
  |---|---|---|---|
  | coverage (ceiling about 0.97 in each) | 0.221 +- 0.019 | 0.027 +- 0.006 | 0.052 +- 0.011 |
  | density | 0.687 +- 0.186 | 0.117 +- 0.092 | 0.322 +- 0.197 |
  | Vendi, synthetic / reference at n = 374 | 14.35 / 188.96 | 2.91 / 31.01 | 2.35 / 27.77 |
  | mean cosine within synthetic / within reference / across | 0.54 / 0.03 / 0.05 | 0.84 / 0.44 / 0.42 | 0.88 / 0.47 / 0.48 |
  | nearest neighbour of a render is a render | 100% | 100% | 100% |

  Neither caption-trained space closes the gap: the renders form one tight cluster apart from
  every photo. On average renders are as similar to photos as photos are to each other, but far
  more similar to one another, so the corpus reads as two or three distinct images. The two
  caption-trained spaces agree on which photos are closest to the renders far more than either
  agrees with DINOv2 (Spearman of margins 0.76 CLIP-SigLIP, 0.58 and 0.51 against DINOv2). CLIP's
  closest pairs match by room type (office, home office, dorm room, music studio, living room);
  SigLIP's lean on darkness and bare walls (corridors, jail cells), with near-black renders in 3 of
  its 12 closest pairs.
- **DINOv2 with the domain direction removed** (`coverage-bench domain`, `--ropt project_out`).
  Estimated from content-matched sets: `stock_q` renders (45, the `corpora` camera protocol)
  against 439 Places photos of the same five room types (`data/places365_val_rooms`), fitted on
  bedroom / kitchen / bathroom and checked on living room / dining room:

  | check (held-out labels) | before | after, 1 direction | after, 3 directions |
  |---|---|---|---|
  | offset along the direction (fit labels: 0.525) | 0.441 | 0 | 0 |
  | gap: norm of the per-label mean difference | 0.651 | 0.539 | 0.542 |
  | renders whose nearest neighbour is a render | 1.000 | 0.842 | 0.842 |
  | renders whose nearest photo has their label (chance 0.2) | 0.895 | 0.895 | 0.895 |

  The first direction generalises: its offset is 84% as large on held-out labels, and removing it
  lets 16% of held-out renders find a photo as nearest neighbour without losing content. Further
  directions only fit the fit labels (render_nn there 0.81 -> 0.31) and do nothing held out. A
  direction from the full, unmatched sets (`corpora` vs the Places subset, cosine 0.74 with the
  matched one) separates a little more on held-out labels (render_nn 0.737) but costs content
  (category 0.895 -> 0.842, i.e. 17 -> 16 of 19 renders): the caveat, though on thin numbers.

  On `corpora` vs the Places subset the matched direction moves little: coverage 0.221 -> 0.250
  (+- 0.019), density 0.687 -> 0.467, recall 0.001 -> 0.010, 99.7% of renders still nearest a
  render, median margin 1.37 -> 1.34. Synthetic Vendi rises 14.35 -> 30.86 (reference unchanged):
  much of the renders' mutual similarity in DINOv2 was the shared direction itself. So the
  first-order offset is real and removable, but most of the gap is not one direction.
- **The same in every space**, as the secondary output `domain_removed/` of each run, with
  directions estimated the same way in each space (held-out labels):

  | | DINOv2 | CLIP | SigLIP 2 |
  |---|---|---|---|
  | held-out offset as a share of the fit offset | 84% | 93% | 97% |
  | held-out gap, before -> after | 0.651 -> 0.539 | 0.660 -> 0.353 | 0.661 -> 0.370 |
  | held-out renders nearest a photo of their label | 0.895 -> 0.895 | 0.684 -> 0.789 | 0.105 -> 0.632 |
  | `corpora` coverage, raw -> direction removed | 0.221 -> 0.250 | 0.027 -> 0.539 | 0.052 -> 0.582 |
  | coverage of 374 near-copies of the reference mean (raw / removed) | 0.086 / 0.076 | 0.907 / 0.904 | 0.944 / 0.948 |

  In the caption-trained spaces the direction is more consistent across labels and removing it
  halves the gap and improves content matching; the closest pairs after removal match by room
  (craft room / dining room, home office / office, home library / living room). But the coverage
  jump is mostly the render cluster moving to the centre of the reference distribution: CLIP and
  SigLIP embeddings share a large common component, so a point at the reference mean already
  scores 0.90-0.95, and after removal the renders sit there (synthetic-reference cosine 0.53 and
  0.57, above reference-reference 0.44 and 0.47; density 5.8 and 9.9 where a matching
  distribution scores 1; recall 0).

- **Shared categories**, `corpora` vs the Places subset: all 374 renders map, to four categories
  (studio 233 craft rooms, office 77, library 50, living room 14); 483 of 1,685 photos map, to 14.
  Ten categories have photos and no renders (bedroom 122, closet 57, hallway 45, bathroom 38,
  attic 20, utility 20, dining room 17, garage 17, kitchen 15, basement 12): the corpus's missing
  room types, by construction. Agreement (a render's nearest mapped photo is of its category,
  against the base rate):

  | | DINOv2 | CLIP | SigLIP 2 | base rate |
  |---|---|---|---|---|
  | office | 0.52 | 0.42 | 0.04 | 0.05 |
  | living room | 0.07 | 0.14 | 0.00 | 0.12 |
  | studio (craft rooms) | 0.05 | 0.00 | 0.05 | 0.06 |
  | library | 0.00 | 0.00 | 0.00 | 0.02 |

  Home offices find office photos well above chance in DINOv2 and CLIP; craft rooms do not find
  art or music studios, so the craft_room -> studio mapping may not hold visually.

Findings to act on:

- **In CLIP and SigLIP, k-NN coverage has no meaningful floor**: a degenerate set at the reference
  mean scores 0.90-0.95. Their coverage numbers need that floor reported beside them, and likely
  a centred space (cosine after subtracting the reference mean) before they can be read.

- The category-level indoor label lets through close-ups that are not room views (products,
  food, equipment) and some exteriors: the per-image CLIP indoor check is worth doing next.
- At n = 374 the reference balls are wide (median radius 0.72 cosine distance), so precision is
  high by construction; it is not evidence that renders look like photos. Larger synthetic sets
  (the 1,678 loop renders) and reference subsets sharpen the measure.
- Per-label coverage needs a minimum count: labels drawn fewer than about 10 times are noise.

## Adaptation (2026-10-26)

The `domain` step and its secondary output are gone. Its single stock-room direction is replaced
by the run's adaptation (`run.adapt`, `adapt.py`), now the headline: per-format centring, one
offset per shared category fitted against a separate pool of reference-like images, then stripping,
cross-fitted over the synthetic rows. The run without adaptation is written to `unadapted/`. Every
report also scores the mean floor. The results above under "domain direction" predate this.

## Deferred

- Calibrating or reducing the render vs photo domain gap; viewpoint matching.
- An S format that renders Infinigen `.blend` scenes itself.
- Sweeps over k; GPU k-NN for references of 100k+ images; the Places train split.
- A per-image indoor check (CLIP zero-shot) if the category-level indoor label proves too coarse.
- Licence: Places is for non-commercial research and education.
