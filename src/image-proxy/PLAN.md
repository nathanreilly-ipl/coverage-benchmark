# Image proxy: implementation plan (draft, 2026-11-17)

A proof of concept of the proxy method on still images, with no cameras. An inpainting diffusion model
is shown half of a photo and scored on its denoising loss for the hidden half. Fine-tune it on a
training set, score held-out real photos again, and read the change per photo and per scene type as
what that training set covers.

**Status:** being built with Stable Diffusion 1.5 inpainting (chosen 2026-11-17; FLUX.1 Fill is the backup).

## Why this version

The video proxy (`src/proxy-model`, [logs](../../docs/research/proxy-model-logs.md)) responded to
fine-tuning, but camera motion and a 135-scene synthetic set got in the way of reading content. This
version removes both for step 1:

- "Unseen" is the masked half of the image, by construction.
- Places365 has about 5,000 training photos per category, so the training set and the test set are
  both real, large and labelled. The only thing a leave-out design changes is content.

It tests whether the model can extrapolate a scene from part of its appearance. It doesn't test
rendering from a new viewpoint.

## Step 1: real photos only

**Question:** when a scene type is left out of training, do held-out photos of that type lose gain,
relative to the other types and beyond run-to-run noise?

### Data

- **Source:** the benchmark's prepared Places365 manifests, read-only
  (`data/places365_train_indoor`, 785,017 photos; `data/places365_val_indoor`).
- **Filter:** the manifests' `kept` flag (no people, room views), as the benchmark's reference uses.
- **Categories trained on (10):** bedroom, living_room, dining_room, home_office, kitchen, bathroom,
  recreation_room, lobby, office, conference_room. Each has at least 2,600 kept training photos.
- **Categories only tested (not trained):** hotel_room and childs_room (near bedroom), restaurant,
  art_studio, classroom. They show how far a left-out type's effect spreads to similar types.
- **Split, per category, fixed by a hash of the photo id:**
  - test: 500 photos from the training pool, never trained on, plus the kept validation photos;
  - train pool: the rest.
- **Training set of a design:** 1,500 photos from each category it includes. A leave-out design tops
  up the other categories equally, so every design has 15,000 photos.
- **Preprocessing:** centre-crop to a square and resize to 512 (the photos' short side is about 512).
  VAE latents are encoded once and cached.

### Task and score

- **Mask:** one half of the image (left, right, top or bottom).
  - Test: two fixed masks per photo, one of left/right and one of top/bottom, chosen by the photo id.
  - Training: a random half per sample, fixed by the sample's index.
- **Prompt:** one fixed empty prompt, so content has to come from the pixels.
- **Score per photo:** the denoising loss on the masked half, at 4 fixed noise levels × 2 noise
  draws, with the noise seeded by the photo id so every model sees the same noise. The loss on the
  visible half is recorded too, as a baseline.
- **Result per photo:** the change in log loss against the pretrained model.

### Fine-tune

- LoRA on the denoiser's attention and feed-forward layers; VAE and text encoder frozen.
- Same loss as scoring, with the model's own training noise-level distribution.
- Every design gets the same number of steps and the same batch size.
- State saved for resuming, as in `src/proxy-model/train_lora.py`.

### Designs (15 fine-tunes)

| Design | Runs |
|---|---|
| All 10 categories | 3 seeds |
| Leave one category out, for each of the 10 | 1 each |
| Leave bedroom out, extra seeds | 2 |
| Pretrained (no fine-tune) | scored once |

### Analysis, fixed before scoring

- **Leave-out effect for category c:** per test photo, the leave-c-out run's change minus the mean
  change of the three full runs. Take its mean over category c's test photos minus its mean over
  the other trained categories' test photos.
- **Noise floor:** the same contrast between pairs of full-run seeds, and between the three
  leave-bedroom-out seeds.
- **Passes if:** the left-out category's effect is positive and outside the noise floor for most
  of the 10 categories.
- **Also reported:**
  - the effect on the test-only categories (does leaving bedroom out cost hotel_room?);
  - the 10 × 10 table of "leaving out row costs column";
  - reliability of the per-photo change across noise draws.
- **Fails if:** leave-out effects are within seed noise. Then the principle doesn't hold even with
  no synthetic-to-real gap, and step 2 isn't worth running.

### Pilot before the runs

1. Score the pretrained model on about 200 test photos: is the masked half harder than the visible
   half, and is the per-photo score reliable across noise draws?
2. Time one fine-tune and one scoring pass, then set steps and batch size.

## Step 1b: how much of a category a training set needs (2026-11-20)

Step 1 compared a category at 0 photos with the same category at 1,667. This step fills in between,
still with real photos only.

**Target.** A photo's **gap**: its change under a run minus its mean change under the three full runs
(the floor: trained on the whole target domain at the same budget), in points. Step 1's leave-out
effect is the gap at 0 photos.

### Designs (30 fine-tunes, `designs.MIX`, drawn once into `mix_designs.json`)

- Total stays at 15,000 photos, 6,000 steps, seed 0: only the split between categories changes.
- Each design reduces 3 of the 10 categories to a low count and gives the other 7 an equal share of
  the rest (1,886 to 2,136 each).
- Low counts: 0, 50, 200 or 800. Over the 30 designs each category is reduced 9 times
  (0 twice, 50 twice, 200 three times, 800 twice), and every pair of categories is reduced together
  1 to 3 times.
- A category's photos in a design are a random subset of its pool, which is extended from 1,667 to
  2,137 photos (`splits_extra.json`; test photos unchanged).

### Scoring

- Block a: as in step 1 (two halves per photo, 2 noise draws). Block b: the other two halves, 2 new
  draws. All 30 new runs and the 16 existing models get both.
- Category-level numbers use both blocks; block a alone is reported as a check against step 1.

### Analysis, fixed before scoring

A **cell** is one design and one test category: the mean gap of that category's test photos.

1. **Dose curve.** Mean gap of a reduced category's own cell at each count (0, 50, 200, 800), over
   categories, with step 1's leave-out cells shown next to the new 0 cells. Also as a share of the
   category's step 1 leave-out effect, pooled as sum of gaps over sum of effects. Interval: bootstrap
   over cells. Reported: the count at which half the leave-out effect is recovered (log interpolation).
2. **Past the floor's amount.** Mean gap of the cells of categories at their full share (1,886 to
   2,136 photos against the floor's 1,500). Compared with the full-run seed noise.
3. **Do reductions add up?** Predict every cell of a design, including the 5 never-trained
   categories, as a sum over its 3 reduced categories: step 1's leave-out table entry (reduced
   category → test category) times the share of the effect that remains at that count (from 1).
   The shares are fitted on half the designs and tested on the other half, both ways.
   Reported: correlation and slope of observed against predicted over cells, and the same for the
   reduced categories' own cells only and for the rest.
4. **Per-photo reliability.** Agreement of a photo's gap between block a and block b within category,
   and the reliability of their mean.

**Then:** refit the embedding predictor (`predictor.py`) with these 30 training sets as fitting data
and step 1's leave-out runs as the test.

## Step 1c: designs not tied to room types, and control embeddings (2026-11-24)

Steps 1 and 1b changed the training set by room type, so a predictor could do well by recovering
room types. This step changes it by region of the embedding instead (`noise_designs.py`).

### Designs (26 fine-tunes, `designs.NOISE`, drawn once into `noise_designs.json` and `noise_members.npz`)

- A smooth random field over the training pool: independent noise per photo, averaged over the
  embedding's 15-nearest-neighbour graph `steps` times (iterated DINOv2). `steps` is the scale.
- Keep 15,000 of the pool's 21,370 photos, sampled with weight exp(contrast × field).
- Scales 8, 20, 50 and 150 steps × contrast 1.5 and 4 × 3 draws, plus 2 uniform draws (no field).
- 6,000 steps, seed 0, both scoring blocks, the same floor as before.

### Analysis, fixed before scoring

A **region** is one of 40 k-means clusters of the 8,504 test photos (iterated DINOv2, fixed seed). A
cell is one design and one region: the mean gap of the region's test photos.

1. **Uniform draws.** The two uniform designs' cells against the floor: the spread caused by which
   photos were drawn, next to the seed noise.
2. **Does the predictor carry over?** The soft-count predictor fitted on the 40 runs of steps 1 and 1b
   only (nothing refitted), applied to the 24 field designs. Reported: correlation over region cells,
   over room-type cells and over photos; each also by scale.
3. **Labels against the embedding.** The same cells predicted from room-type counts alone (step 1b's
   dose curve and step 1's table). Expected to fall behind at small scales, where designs differ
   inside room types.
4. **Control embeddings** (`control_embeddings.py`): random vectors, the colour of the 50th pixel,
   mean colour and an 8 × 8 thumbnail through the same predictor and the same cells.
5. **Gap against local density.** Photos binned by the predictor's input (log ratio of soft counts,
   floor set over design set): mean gap per bin, per scale.

### Distance-weighted fields (2026-11-26, designs `nw_NN`, 24 fine-tunes)

The same starting noise, scales, contrasts and draws as the field designs above, with each averaging
step weighted by exp(−cosine distance / sigma) instead of equally over neighbours. sigma = 0.0935, set
so an edge of median length (0.35) gets the share one neighbour has in the unweighted walk
(0.5 / median degree 21). Each photo's weights are rescaled to total 0.5 as before; without that,
photos with only distant neighbours keep their starting noise and the field is rough.

Analysis, fixed before scoring: the same five points as above, each scale set against its unweighted
twin (share of dropped photos in common, correlation of the measured region cells, predictor and label
accuracy side by side). Nothing is refitted.

## Step 2: synthetic training sets (after step 1 passes)

- Swap the training set for dream-ssl corpus renders: the 6 stills per scene, plus frames from the
  camera-path renders already made for the video proxy.
- Same test photos, same leave-out designs, with corpus room types mapped to Places365 categories by
  `config/categories_scene_corpus.yaml`.
- Compare the per-category gains with the benchmark's coverage on the same photos.

## Later: a predictor trained on the proxy's labels (idea, 2026-11-17)

Use the proxy's per-photo results as ground truth for a cheap image-based coverage score:

- **Labels:** for a test photo and a training set, how much the photo gains (or, for a leave-out
  design, loses).
- **Predictor:** from DINOv2 embeddings of the test photo and of the training photos, predict that
  label. The benchmark's k-NN margin is the simplest such predictor, so this also checks the benchmark.
- **Categories:** group photos in the predictor's learned space, so that a group is "photos that train
  each other", not a hand-labelled scene type.

What it needs from step 1:

- Leave-out effects that clear the noise floor.
- Per-photo labels that are reliable enough. One photo's change agrees across noise draws at only
  about 0.6 with 2 draws, so labels need more draws, or averaging over similar photos.
- More designs than 10 leave-outs, for example random subsets of the training photos, so the
  predictor sees many different training sets.

## Code layout

Separate from the `coverage_benchmark` package and from `src/proxy-model`. It reads the benchmark's
manifests and category table, and copies small pieces from `src/proxy-model` (the LoRA layer, the
scene bootstrap, the process-host settings).

| File | Job |
|---|---|
| `data.py` | read the manifests, apply the filter, make the fixed splits and each design's training list |
| `encode.py` | crop, resize and cache VAE latents |
| `model.py` | load the inpainting model; build its inputs from a latent and a mask; the loss |
| `train_lora.py` | one fine-tune of one design, resumable |
| `score.py` | per-photo scores for one checkpoint, resumable and shardable |
| `report.py` | the leave-out analysis and charts |
| `designs.py` | the designs: categories, seeds, steps |
| `run_lane.sh` | one GPU's queue of runs, for process-host |
| `README.md` | how to run it, and results as they come |

- **Outputs:** `/mnt/data/nathan.reilly/image-proxy/`.
- **Environment:** `src/proxy-model/.venv` (torch and diffusers are already there).
- **Compute:** the process-host 4-GPU job, one run per GPU. Pre-emptible arrays for scoring if needed.
- **Results:** logged in `docs/research/proxy-model-logs.md`.

## Rough cost (estimates, to be measured in the pilot)

For a model of about 0.9B parameters at 512 px, with cached latents:

- one fine-tune of about 3 passes over 15,000 photos: 20–30 minutes on one GPU;
- one scoring pass over about 8,000 test photos: 10–15 minutes;
- all 15 fine-tunes on 4 GPUs: about 3 hours.

## Model options

All take the masked image and the mask as extra inputs, which is what "guess the other half" needs.

| Model | Size | Native size | Loss type | Licence, access | Notes |
|---|---|---|---|---|---|
| Stable Diffusion 1.5 inpainting (`stable-diffusion-v1-5/stable-diffusion-inpainting`) | 0.86B | 512 | noise prediction | OpenRAIL-M, open | Matches the photos' size; fastest; the most used. Recommended to start |
| Stable Diffusion 2 inpainting (`sd2-community/stable-diffusion-2-inpainting`) | 0.87B | 512 | noise prediction | OpenRAIL++, open | Stability's own repo is gone; this is a community re-upload |
| SDXL inpainting 0.1 (`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`) | 2.6B | 1024 | noise prediction | OpenRAIL++, open | Stronger prior, but the photos would be upscaled 2×, and runs cost several times more |
| Wan2.1-Fun-1.3B-InP, on single frames (`alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP`) | 1.3B | 480p video | flow matching | Apache-2.0, open | Same family and code as the video proxy, so results could be compared across the two; not built for still-image inpainting |
| FLUX.1 Fill dev (`black-forest-labs/FLUX.1-Fill-dev`) | 12B | 1024 | rectified flow | non-commercial, gated | The strongest; guidance is distilled into it, which muddies the loss as it did for H3; slow |

Not suitable: inpainting models trained on Places2, such as Moebius. Places2 is the Places365
family, so the test photos' source would be in the pretraining data.
