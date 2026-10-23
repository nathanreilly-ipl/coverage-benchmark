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

Model weights come from the Hugging Face Hub at pinned revisions on first use: `facebook/dinov2-base`
(embeddings) and `PekingU/rtdetr_r50vd_coco_o365` (person detection). Set `HF_HUB_OFFLINE=1` once
they are cached.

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
| `image-manifest-dinov2` | R | a prepared `image-manifest-v1` directory; `--ropt where="label in a,b"`, `--ropt device=cpu` |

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
  and on the full reference; per label; Vendi; nearest-neighbour distances), provenance.
- `reference_coverage.csv`: every reference image, worst covered first, with its nearest
  synthetic image.
- `pca.png`: joint PCA, reference covered vs not covered, synthetic on top.
- `embeddings/`: the vectors. Embeddings are also cached per image under
  `~/.cache/coverage-benchmark` (`--cache-dir`, `--no-cache`).

Parity with agentic-scenes' visual space (reproduces its `compare-corpora` numbers exactly):

```
uv run coverage-bench prepare agentic-renders --src ../agentic-scenes/outputs/front3d --out data/front3d_corner_eye
uv run coverage-bench run ../agentic-scenes/outputs/stock_home data/front3d_corner_eye -o runs/parity --ropt device=cpu
```
