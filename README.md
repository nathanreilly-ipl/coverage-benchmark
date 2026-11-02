# coverage-benchmark

Measures what a synthetic dataset of 3D scenes fails to cover, by comparing it with reference
datasets in a space each reference format defines (embedding + distance). Interiors only for now;
the first reference is Places365 photographs of indoor scenes without people. Design and status:
[docs/PLAN.md](docs/PLAN.md).

## Setup

```
uv sync
uv run pytest            # no model weights or datasets needed
```

Model weights come from the Hugging Face Hub at pinned revisions on first use: `facebook/dinov2-base`,
`apple/DFN5B-CLIP-ViT-H-14-378` (through OpenCLIP, 4 GB) and `google/siglip2-so400m-patch14-384`
(4.5 GB) for embeddings, `PekingU/rtdetr_r50vd_coco_o365` for person detection. Set
`HF_HUB_OFFLINE=1` once they are cached.

## Formats

```
uv run coverage-bench formats
```

lists the synthetic formats (S) and reference formats (R) in detection order, the S -> R
conversions, and the adapters, annotators and embedders. `run` detects both formats from the
directories by default (`--sformat` / `--rformat` name one); options go to the formats as
`--sopt KEY=VALUE` / `--ropt KEY=VALUE`.

| Format | Kind | Directory |
|---|---|---|
| `agentic-renders` | S | agentic-scenes scenes with `renders/<view>_*.png` + sidecar JSON; `--sopt view=`, `--sopt protocol=` |
| `image-folder` | S | any tree of images |
| `image-manifest-dinov2` | R | a prepared `image-manifest-v1` directory in DINOv2 space (appearance); `--ropt where="label in a,b"`, `--ropt device=cpu` |
| `image-manifest-clip` | R | the same directory in CLIP space (DFN5B ViT-H/14, semantics); same options |
| `image-manifest-siglip` | R | the same directory in SigLIP 2 space (So400m/14, semantics); same options |

The reference formats read the same prepared directory, so auto-detection takes the first
(DINOv2); `--rformat image-manifest-clip` or `image-manifest-siglip` picks another. Results are
comparable only within one space.

## Preparing a reference

A reference is prepared once into `image-manifest-v1` (`manifest.csv` + `dataset.json`) in three
stages: an adapter reads the raw download, annotators add columns, filters set `kept` / `reason`.
Filtering is cheap and recomputed on each run, so thresholds change without re-annotating.

Places365 validation images, 20 per category, indoor, without people:

```
P=/mnt/data/nathan.reilly/datasets/places365   # val_large/ + file lists + IO_places365.txt
uv run coverage-bench prepare places365 --src $P --out data/places365_val_indoor_s20 --per-category 20
uv run coverage-bench filter data/places365_val_indoor_s20 --where "places365.io == indoor"
uv run coverage-bench annotate data/places365_val_indoor_s20 person
uv run coverage-bench filter data/places365_val_indoor_s20 --where "places365.io == indoor" \
    --where "person.max_score < 0.5" --sheets
```

`--sheets` writes contact sheets of kept and rejected images to `<dir>/sheets/` for spot checks.

## Running a comparison

```
uv run coverage-bench run ../agentic-scenes/outputs/corpora data/places365_val_indoor_s20 \
    -o runs/corpora_vs_places365_indoor_s20
```

Coverage depends on sample sizes, so the headline metrics use reference subsamples the size of the
synthetic set (`--ref-sample`, `--repeats`), next to the **ceiling**: what a held-out reference
sample of that size scores. Outputs in the run directory:

- `report.json`: formats and detection, metrics (coverage, density, precision, recall at matched n
  and on the full reference; per label; Vendi; nearest-neighbour distances), settings, provenance.
- `config.yaml`: the settings resolved for the run.
- `reference_coverage.csv`: every reference image, worst covered first, with its radius, nearest
  synthetic image, distance and margin (distance / radius; below 1 is covered).
- `closest_pairs.csv`: the closest synthetic/reference pairs, no image used twice.
- `embeddings/`: the vectors and the files they came from. Embeddings are also cached per image
  under `~/.cache/coverage-benchmark` (`--cache-dir`, `--no-cache`).
- Three previews (`--no-preview` skips them):
  - `projection.png`: a 2D map of both sets. PCA by default (fitted on both sets or on the reference,
    any two components), or UMAP with a chosen metric (`preview.projection` in `config/preview.yaml`).
    `preview.projection.style` draws it as `blobs` (the default: each shared category's reference rows
    as a wash of its colour, opacity following their density, a line at half its peak, the synthetic
    rows on top in the same colours), `margin` (reference points coloured by margin) or `density`
    (the reference as a black-to-red density field). A reading aid: no 2D map keeps the embedding's
    neighbourhoods exactly.
  - `decision.png`: each reference point's radius against its nearest-synthetic distance, with
    y = x. The coverage decision itself, with no projection: under the line is covered, and the
    height above it says how far a miss is.
  - `coverage_sheet.jpg` (`preview.sheet.mode: coverage`, the default): the uncovered reference images grouped
    into areas, a few examples of each, then covered pairs (reference image and the synthetic image covering it),
    each beside the projection with its rows highlighted.
  - `comparison_sheet.jpg` (`preview.sheet.mode: pairs`): random synthetic and reference images, then the closest pairs.
  - `categories.png`: one panel per shared category (see below).

`coverage-bench preview RUN_DIR` redraws a run's previews from its saved outputs, e.g. with other
preview settings, without recomputing anything.

## Shared categories

`config/categories.yaml` defines one vocabulary of room categories (bedroom, bathroom, kitchen,
dining_room, living_room, office, library, studio, hallway, closet, utility, garage, basement,
attic) and, per label source, a table mapping that source's labels onto it; anything unlisted is
n/a. Synthetic formats name their label source (`agentic-renders`; agentic rooms typed `other`
use the type their spec declared, e.g. `craft_room`); a prepared reference's source is its
adapter (`places365`). Mappings are deliberately conservative; edit them freely.

With categories (`run.categories`, null to switch off) a run reports, per category: how many rows
each set holds, coverage of the category's reference rows by the category's synthetic rows alone
(at matched n, with its ceiling when the reference is large enough), and agreement: the share of
its synthetic rows whose nearest mapped reference row is of the same category, against the base
rate. `categories.png` draws one panel per category on the projection: that category's reference
rows (circles) and synthetic rows (dark diamonds) in one hue, everything else gray.

## Adaptation: the space the headline is measured in

Renders and photos differ by how they were made as well as by what they show. Before measuring,
a run moves both sets (`run.adapt`, `src/coverage_benchmark/adapt.py`):

1. **Centring**: subtract the reference mean from every vector and rescale to unit length.
   `centre: auto` follows the reference format: on for CLIP and SigLIP 2, whose embeddings share a
   large common component (without it, near-copies of the reference mean cover 0.90 to 0.95 of the
   reference), off for DINOv2.
2. **Room-type offsets**: every shared category (`run.categories`) with at least `min_synthetic`
   synthetic rows and `min_pool` pool rows gets one offset, its average synthetic row minus its
   average pool row; the offsets are removed from every vector, so each such category's averages
   coincide. Categories below the thresholds, and synthetic labels outside the shared categories,
   are listed in the report.
3. **Stripping**: a render-vs-photo classifier's directions are removed until it finds none
   (`strip`, on by default). After the offsets it usually finds nothing; it matters for rows
   whose category got no offset.

The directions are fitted against the **pool** (`adapt.pool`, default the Places365 training
photos of indoor categories without people, `data/places365_train_indoor`): a prepared directory
the reference format reads, disjoint from the reference, so nothing is fitted on the images being
measured. They are **cross-fitted** (`folds`, default 2): each synthetic row is moved by
directions fitted without it. The report's `adaptation` block lists what was applied and checks,
per category, the gap between the average synthetic and pool rows before and after, beside the
gap sampling alone gives. The run without adaptation is also written, to `<out>/unadapted/`.

The pool is prepared like the reference:

```
I=$(python3 -c "print(','.join(c.split('/', 2)[2] for c, v in (l.split() for l in open('$P/IO_places365.txt')) if v == '1'))")
uv run coverage-bench prepare places365 --src $P --out data/places365_train_indoor --split train --categories "$I"
uv run coverage-bench filter data/places365_train_indoor --where "places365.io == indoor"
uv run coverage-bench annotate data/places365_train_indoor person
uv run coverage-bench filter data/places365_train_indoor --where "places365.io == indoor" --where "person.max_score < 0.5"
```

(`$P/data_large/` must hold the training images of those categories.) `--set run.adapt.pool=null`
measures without offsets or stripping; centring still follows `run.adapt.centre`. Every report also
scores the **mean floor** (`run.metrics.mean_floor`): as many near-copies of the reference mean as
synthetic rows, high only when the space has a hub every image sits near.

## Settings

Everything tunable lives in `config/`, one YAML file per step, each listing every setting with
a comment: `prepare.yaml` (adapter defaults, annotator models, contact sheets), `embed.yaml`
(embedder models, batching, cache), `run.yaml` (formats, k-NN metrics, outputs) and
`preview.yaml` (projection method and UMAP parameters, colouring, sheet layout). Every command
layers, in order: code defaults < `config/<step>.yaml` < `--config FILE` (top-level keys are step
names) < `--set STEP.KEY.PATH=VALUE` < flags such as `-k`. Unknown keys are errors.

```
uv run coverage-bench config preview                                  # resolved settings
uv run coverage-bench run SYNTH REF -o OUT --set run.metrics.k=10 --set preview.projection.method=pca
uv run coverage-bench preview OUT --set preview.colour.by=covered
```

Parity with agentic-scenes' visual space (reproduces its `compare-corpora` numbers exactly):

```
uv run coverage-bench prepare agentic-renders --src ../agentic-scenes/outputs/front3d --out data/front3d_corner_eye
uv run coverage-bench run ../agentic-scenes/outputs/stock_home data/front3d_corner_eye -o runs/parity --ropt device=cpu
```
