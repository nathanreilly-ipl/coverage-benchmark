# Image proxy

A proof of concept of the proxy method on still images, with no cameras. Stable Diffusion 1.5
inpainting is shown half of a photo and scored on its denoising loss for the hidden half. A fine-tune
on some training set changes that loss on held-out real photos; the change per photo and per scene
type is read as what the training set covers.

The plan and its fixed analysis are in [PLAN.md](PLAN.md). Results are logged in
[docs/research/proxy-model-logs.md](../../docs/research/proxy-model-logs.md). This code is separate
from the `coverage_benchmark` package and from the video proxy (`src/proxy-model`); it reads the
benchmark's prepared Places365 manifests and uses the video proxy's Python environment.

## Step 1: real photos only

Every run fine-tunes on 15,000 Places365 training photos and is scored on about 8,500 held-out
photos from 15 room categories. Runs differ only in which categories they train on (`designs.py`):
all 10, or 9 with one left out.

| Step | Command | Output (under `/mnt/data/nathan.reilly/image-proxy`) |
|---|---|---|
| Splits | `python data.py` | `splits.json`: per category, test photos and the training pool |
| Latents | `python encode.py` | `latents/<category>.npy`: each photo whole, and with each half greyed out |
| Pretrained scores | `python score.py pretrained` | `scores/pretrained.npz`, `samples/pretrained/` |
| A run | `python train_lora.py RUN`, then `python score.py RUN` | `runs/RUN/`, `scores/RUN.npz`, `samples/RUN/` |
| All runs | `run_lane.sh GPU_SLOT RUN ...` under process-host, one lane per GPU | as above |
| Report | `python report.py` | `report/index.html` |

`python` is `../proxy-model/.venv/bin/python`.

- **Model:** `stable-diffusion-v1-5/stable-diffusion-inpainting`, fp16 safetensors, in `models/sd15-inpainting`.
- **Prompt:** one fixed empty prompt.
- **Masks:** a half of the image. Scoring uses two fixed masks per photo (one of left/right, one of
  top/bottom); training draws a random half per sample.
- **Score:** squared error of the predicted noise on the hidden half, at timesteps 200, 400, 600 and
  800, with 2 noise draws seeded by the photo id.
- **Fine-tune:** LoRA of rank 64 on the denoiser's attention and feed-forward layers, constant lr 1e-4,
  6,000 steps of 16 photos (13 minutes per 3,000 steps on one GPU; scoring takes about 17 minutes).

## Step 1b: mixed designs (2026-11-20)

How much of a category a training set needs: 30 fine-tunes that each reduce three categories to 0, 50,
200 or 800 photos at the same total (`designs.MIX`, fixed in `mix_designs.json`; plan and analysis in
PLAN.md, "Step 1b").

| Step | Command | Output |
|---|---|---|
| Extra pool photos | `python encode.py` | `splits_extra.json`, `latents/<category>.extra.npy` (470 more per trained category) |
| One task | `mix_task.sh RUN` | a mixed design: fine-tune, scores, block b scores; an existing run: block b scores only |
| The batch, pre-emptible queue | `sbatch --array=0-45 mix.sbatch` | one array task per entry of `designs.TASKS` |
| The batch, this machine's GPU | `mix_lane.sh ARRAY_JOB_ID` | takes waiting tasks out of the queue and runs them here |
| Report | `python mix_report.py` (`mix_finish.sh` rebuilds it every 30 minutes) | `report/mix.html`, `report/mix_summary.json` |

- **Block b** (`score.py RUN --block b`, `scores_b/`): the photo's other two halves with new noise, so a
  and b together are four halves and 4 draws per photo. Block a is unchanged by it.
- **Stopping:** the trainer saves its state every 500 steps and on SIGTERM, and the scorer keeps finished
  categories, so a pre-empted task continues. Two identical uninterrupted fine-tunes already differ
  slightly (GPU arithmetic is not deterministic), and a continued run differs from its original by no more.
- **One GPU cannot be shared:** a fine-tune and a scoring pass on the same GPU each run at under half speed.

Results (30 designs; full tables in the log):

- A category's gap to the floor falls slowly with its photo count: +0.116 points at 0, +0.102 at 50, +0.080 at
  200, +0.040 at 800, and −0.013 at about 2,000 (the floor has 1,500).
- Reductions do not simply add: with home office reduced too, office at 0 costs +0.12 to +0.15 against +0.05 alone.
- `mix_predictor.py` predicts a design's cells from embeddings alone (a soft count of nearby training photos):
  0.93 over cells in both directions between step 1's leave-outs and the mixed designs.
- One photo's gap is tied to the hidden half: it agrees across noise draws for the same half (0.45) and not
  across opposite halves (0.00).

## Step 1c: noise-field designs and control embeddings (2026-11-24)

Training sets that differ by region of the embedding instead of by room type, and deliberately poor
embeddings put through the same predictor (plan and analysis in PLAN.md, "Step 1c").

| Step | Command | Output |
|---|---|---|
| Draw the designs (done once) | `python noise_designs.py make`, then `preview` | `noise_designs.json`, `noise_members.npz`, `report/img/noise_designs.png` |
| The batch | `sbatch --array=0-25 --export=ALL,LIST=NOISE_TASKS mix.sbatch` | `runs/nz_NN/`, `scores/`, `scores_b/` |
| Control embeddings on the earlier runs | `python control_embeddings.py` | `predictor/control_results.json` |
| Report | `python noise_report.py` (about 15 minutes of CPU) | `report/noise.html`, `report/noise_summary.json` |

Results: the predictor fitted on the 40 earlier runs reaches 0.87 over region cells of the 24 field designs
(0.77 at the smallest scale, 0.92 at the largest); room-type counts reach 0.73 (0.55 and 0.80); the colour of
the 50th pixel 0.16; random vectors 0.00. Full tables are in the log.

## Pilot (2026-11-17)

One fine-tune on all 10 categories, scored on 60 test photos per category. "Gap" is the trained
categories' change minus the never-trained categories', in points.

| Setting | Trained categories | Never-trained | Gap |
|---|---|---|---|
| lr 1e-4, constant, 3,000 steps | −0.32% | −0.24% | −0.08 |
| lr 1e-4, constant, 6,000 steps | −0.40% | −0.26% | −0.14 |
| lr 1e-4, cosine decay, 6,000 steps | −0.37% | −0.27% | −0.11 |
| lr 3e-5, cosine decay, 6,000 steps | −0.28% | −0.22% | −0.07 |
| lr 3e-4, constant, 3,000 steps | −0.22% | −0.14% | −0.09 |
| lr 1e-3, constant, 3,000 steps | +1.25% | +1.07% | +0.18 |

- The fine-tune moves this model's hidden-half loss by a few tenths of a percent at most.
- Higher learning rates make it worse; the part specific to trained categories grows with steps.
- The pretrained model's hidden-half loss is about 13× its visible-half loss. A photo's score agrees
  across noise draws at 0.997; a photo's change agrees at about 0.6.
- The runs use lr 1e-4, constant, 6,000 steps.
- **Samples:** every scored model inpaints the same 12 test photos with the same noise.

## Step 1 results (2026-11-18)

All 15 fine-tunes ran (about 2.7 hours on 4 GPUs). The full tables are in the
[log](../../docs/research/proxy-model-logs.md); the report with charts and every model's inpainting
attempts is `/mnt/data/nathan.reilly/image-proxy/report/index.html`.

- **The test passed.** Leaving a category out costs that category's own test photos in all 10 cases:
  from +0.03 points (dining room) to +0.33 (bathroom), against a noise floor of 0.013 (SD) and 0.036
  (largest). 7 of 10 are wholly above the largest noise value.
- **Other trained categories are unaffected,** within ±0.01 points.
- **Similar categories that were never trained on are affected:** leaving bedroom out costs hotel room
  as much as bedroom itself (+0.12), and leaving conference room out costs classroom +0.08.
- **Seeds agree:** bedroom left out gives +0.13, +0.13, +0.12.
- **The effects are small in absolute terms.** The whole fine-tune gain is about 0.4%, and a left-out
  category loses 11–60% of its gain.

## Benchmark check (2026-11-19)

`python benchmark_check.py extract`, then `report`: does the coverage benchmark's k-NN score, in its own
embeddings, predict the leave-out effects above? It reads the benchmark's embedding cache and its `knn.decide`,
and writes `report/benchmark_check.html`.

- **By category it does:** the benchmark's table correlates with the proxy's at 0.92 (0.72 on off-diagonal cells,
  0.84 on never-trained categories). Labels alone reach 0.73 and say nothing off the diagonal.
- **The iterated DINOv2 embedding and plain DINOv2 give the same result.** CLIP and SigLIP 2 are close behind.
- **By photo it barely does:** rank correlation 0.16–0.18 within the left-out category, against a ceiling of
  about 0.76.
- The benchmark's cache keys no longer match the photos' paths, because the dataset directory became a symlink
  on 2026-11-06. The script matches on the path below `places365/`, size and modification time.

## Trained predictor (2026-11-19)

`python predictor.py`, then `python predictor_report.py`: a soft version of the benchmark's nearest-neighbour
score with a fitted temperature, linear metric and per-photo sensitivity, on DINOv2, iterated DINOv2, CLIP and
SigLIP 2. It is fitted on nine leave-out runs and 60% of the test photos, and scored on the tenth run's other
photos. Page: `report/predictor.html`.

- **Fitting a metric gains nothing** over the embedding as it is: per-photo rank agreement stays at 0.17–0.23
  against a ceiling of 0.77.
- **Without regularisation it overfits:** 0.57–0.61 on the photos it was fitted on, 0.09–0.12 on a held-out run.
- **CLIP and SigLIP 2 with a fitted temperature** are the best per photo (0.23); DINOv2 is best on the table of
  categories.
- The metric fitted on all ten runs is saved per embedding in `predictor/metric_<embedding>.pt`.
