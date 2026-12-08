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
| `scene-corpus` | S | dream-ssl `make-corpus` output, `<room>__<variant>/<seed>/{scene.json,renders/}`: `--sopt views=center` (or `corner`, `center,corner`); `--sopt aggregate=none` (one row per render, so a photo is matched to a scene's best view) or `mean` (one row per scene); `--sopt rooms=a,b`, `--sopt variant=` |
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

The default reference (`run.reference`) is every Places365 validation image that is indoor,
without people and a room view: 4,604 of 36,500.

```
P=/mnt/data/nathan.reilly/datasets/places365   # val_large/ + file lists + IO_places365.txt
uv run coverage-bench prepare places365 --src $P --out data/places365_val_indoor --split val
uv run coverage-bench filter data/places365_val_indoor --where "places365.io == indoor"
uv run coverage-bench annotate data/places365_val_indoor person
uv run coverage-bench filter data/places365_val_indoor --where "places365.io == indoor" \
    --where "person.max_score < 0.5" --sheets
uv run coverage-bench annotate data/places365_val_indoor room_view
```

`--per-category 20` on `prepare` gives the smaller reference the first runs used,
`data/places365_val_indoor_s20` (938 room views).

`--sheets` writes contact sheets of kept and rejected images to `<dir>/sheets/` for spot checks.

Two more annotators:

- **`room_view`:** linear probes on the three embeddings, trained on the 459 hand labels in
  `config/room_view_labels.csv`, give each image's chance of being a usable room view, and of
  showing an animal. Runs filter on them with
  `--ropt where="room_view.score > 0.5; room_view.animal < 0.5"` and `run.adapt.pool_where`.
- **`holdout`:** a fixed pseudo-random `holdout.part` (0–99) per image, so one prepared directory
  can give two disjoint sets that both use its embedding cache.

A tenth of the training pool as a reference, the other nine tenths as the pool:

```
uv run coverage-bench annotate data/places365_train_indoor holdout
uv run coverage-bench run SYNTH -o OUT --config config/experiments/scene_corpus_vs_places365_train_holdout.yaml
```

The hold-out settings keep `holdout.part < 10` as the reference and `>= 10` as the pool. The
adaptation refuses a pool that shares an image with the reference.

## Running a comparison

```
uv run coverage-bench run ../agentic-scenes/outputs/corpora -o runs/corpora_vs_places365_val_indoor
uv run coverage-bench run SYNTH data/places365_val_indoor_s20 -o OUT     # another reference
```

Coverage depends on sample sizes, so the headline metrics use reference subsamples the size of the
synthetic set (`--ref-sample`, `--repeats`), next to the **ceiling**: what a held-out reference
sample of that size scores.

Each reference image also gets its own covered/uncovered decision, for the CSV, the sheets, the
decision plot, ablations and coverage-eval (`run.metrics.decision`):

- **`matched`** (the default): the decision a matched subsample makes. An image is covered when a
  synthetic image is nearer than its k'-th nearest reference image, with k' about
  (k − 1/3) × (n − 1) / (m − 1) for a reference of n and subsamples of m. That is the same share of the
  reference as k is of m, whatever the reference's size. Equivalently, the image is covered when a
  random subsample of m holding it would count it covered at least half the time. That chance is
  saved per image, and its mean over the reference is the headline's expected value.
- **`full`**: the radius is at the k-th nearest image of the whole reference. That is the same as
  matched when the reference is the synthetic set's size, but it gets stricter as the reference
  grows. Runs made before this setting used it.

Outputs in the run directory:

- `report.json`: formats and detection, metrics (coverage, density, precision, recall at matched n
  and on the full reference; per label; Vendi; nearest-neighbour distances), the per-image decision
  (`decision`: its rule, k', share covered and mean chance), settings, provenance.
- `config.yaml`: the settings resolved for the run.
- `reference_coverage.csv`: every reference image, worst covered first, with its radius, nearest
  synthetic image, distance and margin (distance / radius; below 1 is covered). It also gives
  `closer`, the number of other reference images nearer than the nearest synthetic one, and, under
  `matched`, `chance`.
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

### Ablating a category

`coverage-bench ablate RUN_DIR` measures a finished run again, once for each shared category of its
synthetic rows, with that category's synthetic rows removed. It works from the run's saved vectors,
so the space is the run's own and nothing is refitted.

```
uv run coverage-bench ablate RUN_DIR --set preview.sheet.coverage.areas=18 --set preview.sheet.coverage.pairs=24
uv run coverage-bench ablate RUN_DIR --category bedroom --controls 0
```

- **Same subsamples:** coverage at matched size uses the run's reference subsamples (its
  `ref_sample` and seed), and the per-image decision uses the run's rule and radii. Removing rows can
  therefore only lose coverage, and what an ablation loses is what the removed rows alone covered.
- **Control:** removing as many synthetic rows drawn at random (`--controls` draws, default 20)
  gives the loss expected from fewer rows alone.
- **Outputs:** `RUN_DIR/ablation/` holds:
  - `without_<category>/`, a run directory with every preview. Its coverage sheet adds a focus
    section of the category's reference rows, each under its nearest remaining synthetic row.
  - `summary.json` and `summary.txt`, with coverage overall and per reference category, and the
    reference labels that lose covered rows.
  - `ablation.png`, showing each category's own reference rows covered with all rows, without the
    category and without random rows, beside a table of the coverage each ablation takes from
    every reference category.
- **Settings:** the run's own; `--config` and `--set` override them (previews are all drawn unless
  `--set run.outputs.previews=...` says otherwise). There is no random floor; the mean floor is kept.

## Shared categories

`config/categories.yaml` defines one vocabulary of room categories (bedroom, bathroom, kitchen,
dining_room, living_room, office, library, studio, hallway, closet, utility, garage, basement,
attic) and, per label source, a table mapping that source's labels onto it; anything unlisted is
n/a. Synthetic formats name their label source (`agentic-renders`, `scene-corpus`; agentic rooms typed `other`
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

`run.adapt.learned` removes further directions after all of the above, from both sets and the
floors: a round's `directions.npz` from `coverage-iterate`. That way a new reference can be measured
in an iteration's space, e.g.
`--set run.adapt.learned=RUN_DIR/iterations/places365/round_01/directions.npz`. With the same
synthetic set and pool this reproduces the round's space exactly (the iteration's `--export`).

## Checking the coverage decision by hand

`coverage-eval` (in `src/tools/`, kept apart from the format-agnostic package because it relies on
how a k-NN run decides coverage) collects a person's own covered/uncovered judgements on a finished
run and scores the run's decisions against them. The headline is **recall of uncovered photos**:
of the photos the person judged uncovered, the share the run also calls uncovered (target: above 0.95).

```
uv run coverage-eval --run runs/scene_corpus_center_best_vs_places365_indoor_s20_dinov2    # labelling page
uv run coverage-eval --run runs/scene_corpus_center_best_vs_places365_indoor_s20_dinov2 --score
```

- **What the page shows:** one reference photo at a time and the `--show` (default 8) synthetic rows
  nearest to it. Neighbours come from the run's own saved vectors and distance, checked against its
  `reference_coverage.csv`. Under `aggregate=mean`, each row is a scene, and the page shows all of
  that scene's renders.
- **Which decision:** the run's own `run.metrics.decision`, checked against its CSV (`full` for
  runs made before the setting). `coverage-iterate` applies the same rule to its stand-in sets, at
  their own sizes, so an iteration started on an older run keeps that run's rule.
- **What it hides:** the run's decision, distances, labels and synthetic ids for each photo.
- **Answers:** a rating from 1 to 5 (keys 1–5), or X for not a room view; ← goes back to revise an answer.
  - 5 means a synthetic image matches the photo as closely as is reasonably possible, and 1 means
    nothing covers it.
  - 3 is neutral, the same as unsure.
  - `--scale verdict` asks covered, not covered or unsure instead (keys C, U, S). That was the
    earlier scale, and answers given on it still count.
- **Matching image (optional):** before answering, click the synthetic image that matches the photo
  best, and click it again to clear. ⤢, or a click on the photo, enlarges an image; in the enlarged
  view, M picks it. The pick is saved with whatever answer follows (`match`, plus `match_render` for a
  scene's render). Only picks on covered answers are pairs, but every pick is kept.
- **Scores panel:** the Scores button (key P), hidden until opened, shows the run's recall and
  precision against your answers. It updates only when your answer count reaches a multiple of 10
  (`--score-every`), so no single answer or revision moves it and the run's call on one photo can't
  be read off a change.
- **Order:** photos come in one fixed random order shared by every run on the same reference.
  Photos already answered for this run are skipped, so the answered photos are always a random sample.
- **Where answers go:** they are appended to `RUN_DIR/human_eval/answers.jsonl`, each with the
  synthetic rows that were shown. An answer counts only while the run still shows those rows, so
  measuring a run again with other vectors asks those photos again.
- **The score (`--score`):**
  - ratings 1–2 and not covered count as uncovered, and 4–5 and covered as covered; 3, unsure and not
    a room view are left out;
  - the confusion table;
  - recall, precision and agreement, each with a Wilson 95% interval;
  - a table of each rating against the run's decision;
  - how many answers picked a matching image, and for covered answers its place among those shown
    (1 = nearest);
  - every missed photo and every false alarm, plainest disagreements first.
- **Access:** the server listens on localhost:8765, both 127.0.0.1 and ::1 (`--port`). From VS Code,
  open the port from the Ports panel; use Forward a Port if it isn't listed.

## Iterating the space on photos alone

`coverage-iterate` (`src/tools/coverage_eval/iterate.py`, settings in `config/iterate.yaml`) runs
rounds of the same human eval on Places365 photos only. One pool sample stands in for the synthetic
set and another for the reference, so a pair rated covered differs only by what you don't count
against coverage, never by how an image was made. Each round fits directions from your answers and
removes them from the run's space.

```
uv run coverage-iterate --run runs/scene_corpus_center_best_vs_places365_indoor_s20_dinov2   # page
uv run coverage-iterate --run RUN_DIR --status         # rounds, answers, directions, test scores
uv run coverage-iterate --run RUN_DIR --export         # the run measured again in the current round's space
```

- **The space:** the run's reference-side transform (centring, room-type offsets, stripped
  directions), recovered from its saved reference vectors and checked against every one of them.
  Round r's space removes, on top of that, every direction learned before round r.
- **Photos:** from the run's adaptation pool, disjoint from its reference. The reference set is 1,000
  photos in the run's reference mix of Places labels, 30% of them held out for testing. Each batch
  draws 100 stand-ins in the run's synthetic mix of categories (20 each of its 5 room types) and asks
  about 10 photos. `--set synthetic.size=N` changes the stand-in count of a running iteration, for new
  batches.
- **Training batches:** photos never asked before, mixed so that about half should come out covered.
  The share from the stand-ins' room types follows your answers so far (20–80%). Within each part,
  photos the round's space calls covered and photos it calls uncovered alternate. You can't see
  either split.
- **Train next round** (or `--train`): ratings 4–5 become pairs of the photo and your picked match,
  or the nearest stand-in if you picked none; ratings 1–2 pair the photo with the nearest stand-in.
  - It does nothing below 30 usable answers, or below 10 on either side.
  - A direction is removed when it carries a larger share of the covered pairs' differences than of
    the uncovered pairs', and passes two checks: it beats what shuffled covered/uncovered labels
    give, and it keeps turning up when the pairs are resampled. At most 3 are removed per round;
    when none passes, nothing changes.
  - A summary then says what was removed, how much of the spread between and within Places
    categories it carries, and how many nearest images changed.
- **Test precision/recall:** fixed held-out photos and draws, the same in every round, so rounds
  differ only by their space. An answer counts for every round that shows the same images, whichever
  round it was given in, so testing one round also scores the others where their spaces agree. The
  Scores panel (test only) updates every 10 answers and lists the earlier rounds on the answers that
  count for them. Round 0 can be tested too, as the baseline. Next round is always available.
- **Where things go:** `RUN_DIR/iterations/<name>/` holds the settings, the recovered space, the
  photos, the batches, and per round its directions, answers and training summary. `--export` writes
  `round_NN/run/`, a run directory `coverage-eval --run` scores. Its answers start as a copy of the
  run's, so they count where the shown images are unchanged.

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
