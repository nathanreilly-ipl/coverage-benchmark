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
  - `projection.png`: a 2D map of both sets, reference points coloured by margin. PCA by default
    (fitted on both sets or on the reference, any two components), or UMAP with a chosen metric
    (`preview.projection` in `config/preview.yaml`). A reading aid: no 2D map keeps the embedding's
    neighbourhoods exactly.
  - `decision.png`: each reference point's radius against its nearest-synthetic distance, with
    y = x. The coverage decision itself, with no projection: under the line is covered, and the
    height above it says how far a miss is.
  - `comparison_sheet.jpg`: random synthetic and reference images, then the closest pairs.

`coverage-bench preview RUN_DIR` redraws a run's previews from its saved outputs, e.g. with other
preview settings, without recomputing anything.

## Removing the render-vs-photo direction

`coverage-bench domain` estimates the domain offset of a reference space, in any reference
format (`--rformat`), from labels both sets share, so content differences cancel (per label: mean
render minus mean photo; averaged over labels). It checks the direction on held-out labels and
writes a directions file that records the embedder it was estimated with. Settings:
`config/domain.yaml`.

Every run then also writes a **secondary output**, `<out>/domain_removed/`: the same run with the
direction removed from both sets (its own report, CSVs, embeddings, and the previews listed in
`run.outputs.domain_removed.previews`, default the projection). The primary outputs are untouched.
A run uses the first file in `run.outputs.domain_removed.directions` estimated in its own space,
and skips the secondary output, saying why, when none is. `--ropt project_out=FILE` instead removes
the direction from the primary outputs themselves.

```
R="label in bedroom,kitchen,bathroom,living_room,dining_room"
uv run coverage-bench prepare places365 --src $P --out data/places365_val_rooms
uv run coverage-bench filter data/places365_val_rooms --where "places365.io == indoor" --where "$R"
uv run coverage-bench annotate data/places365_val_rooms person
uv run coverage-bench filter data/places365_val_rooms --where "places365.io == indoor" --where "$R" --where "person.max_score < 0.5"
for f in dinov2 clip siglip; do                                    # fit bedroom/kitchen/bathroom, check living/dining
  uv run coverage-bench domain ../agentic-scenes/outputs/stock_q data/places365_val_rooms \
      --rformat image-manifest-$f -o data/domain/${f}_stockq_vs_places_rooms.npz
done
```

Caution for CLIP and SigLIP: their embeddings share a large common component (photos' mean
cosine to each other about 0.45, against 0.03 in DINOv2), so a point near the reference mean falls
inside most k-NN balls. 374 near-copies of the reference mean score coverage 0.90 (CLIP) and 0.95
(SigLIP) against 0.09 in DINOv2. Coverage in those spaces, and how it changes when a direction is
removed, needs that floor beside it.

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
