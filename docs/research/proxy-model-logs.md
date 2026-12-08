# Proxy model logs

Dated entries on proxy-model experiments: what was run and what came out. Code and fuller notes are in
[src/proxy-model](../../src/proxy-model/README.md); the plan is in [proxy-ground-truth.md](proxy-ground-truth.md).

## 2026-11-09: Phase 2 pilot, two fine-tunes

Two fine-tunes have been run, both from the same pretrained model and both tested on the same reference.

**Shared setup**

- **Pretrained model:** Wan2.1-Fun-V1.1-1.3B-Control-Camera.
- **Fine-tuning:** LoRA rank 64 on the transformer, 2,000 steps of 4 clips each.
- **Reference:** the 792 real clips from phase 1 (468 ScanNet++ turn-in-place sweeps, 324 DL3DV walking clips),
  scored with the same noise each time. No reference scene is in either fine-tune set.
- **Results:** the change in loss against the pretrained model, so negative is better.
- **Seen and unseen:** regions of a reference clip's later frames that its input frame does or doesn't show. They
  don't refer to training data.

**Results on the reference**

| Run | Fine-tuned on | Checkpoint | ScanNet++ unseen | ScanNet++ seen | DL3DV unseen | DL3DV seen |
|---|---|---|---|---|---|---|
| Baseline | nothing (pretrained) | n/a | 0 | 0 | 0 | 0 |
| Real control | 126 real DL3DV scenes outside the reference: 2,342 walking clips | step 1,000 | −0.8% | +0.1% | −2.4% | −3.6% |
| Real control | same | step 2,000 | −0.7% | +1.3% | −2.8% | −4.1% |
| Synthetic test | 126 dream-ssl corpus scenes, rendered: 3,024 clips, 70% turn-in-place and 30% walks | step 1,000 | −2.0% | −4.0% | −0.4% | −0.2% |
| Synthetic test | same | step 2,000 | −2.0% | −3.9% | −0.3% | −0.1% |

The 95% intervals (resampling scenes) are within about ±0.2% on every cell.

**Each run on its own held-out scenes** (9 scenes it never trained on, from the same set):

- **Control:** loss fell 1–10%, more at high noise.
- **Corpus:** loss fell 5–13%.

**Room-type check**

Covered minus uncovered scene types, on unseen regions at step 2,000, in points. Negative would mean covered types
gained more. The covered and uncovered groups were fixed before the corpus run was scored.

| Run | ScanNet++ | DL3DV | Pooled |
|---|---|---|---|
| Real control (placebo) | −0.0 [−0.2, +0.1] | −0.3 [−0.7, +0.1] | −0.1 [−0.3, +0.0] |
| Synthetic test | +0.2 [−0.0, +0.6] | −0.2 [−0.5, +0.0] | +0.1 [−0.1, +0.4] |
| Synthetic minus control | +0.3 [+0.1, +0.5] | +0.1 [−0.3, +0.5] | +0.2 [+0.0, +0.4] |

**Proposed but not run**

- Corpus rotations-only.
- Corpus walks-only.
- Corpus without bedrooms and living rooms.

## 2026-11-17: Phase 2 follow-up, four corpus fine-tunes

Four more fine-tunes on the dream-ssl corpus, each compared with the pilot's full-corpus run (seed 0).

**Setup**

- Same pretrained model, LoRA, 2,000 steps of 4 clips, reference and noise as the 2026-11-09 entry.
- Scored at step 2,000 only.
- Run as one `process-host` job with 4 GPUs, one run per GPU.

| Run | Trains on |
|---|---|
| Rotations only | the corpus's turn-in-place clips (2,129) |
| Walks only | the corpus's walking clips (895) |
| No bedrooms or living rooms | the corpus without those two room types (2,352 clips) |
| Full, seed 1 | the full corpus (3,024 clips) with another seed |

**Results on the reference** (change against the pretrained model)

| Run | ScanNet++ unseen | ScanNet++ seen | DL3DV unseen | DL3DV seen |
|---|---|---|---|---|
| Real control (pilot) | −0.7% | +1.3% | −2.8% | −4.1% |
| Full, seed 0 (pilot) | −2.0% | −3.9% | −0.3% | −0.1% |
| Full, seed 1 | −1.8% | −4.2% | −0.0% | +0.3% |
| Rotations only | −2.0% | −5.0% | +2.4% | +4.3% |
| Walks only | −1.8% | −2.8% | −0.2% | +0.0% |
| No bedrooms or living rooms | −2.2% | −5.7% | −0.2% | +0.0% |

The 95% intervals (resampling scenes) are within about ±0.25% on every cell.

**Two runs of the same design** (seed 1 minus seed 0)

- Source averages differ by 0.1–0.4 points.
- The two runs' per-clip changes agree in rank at 0.77–0.85.

**Leave-out test on the reference** (fixed before scoring)

Per clip: a run's change minus the full run's (seed 0), on ScanNet++ unseen regions. The test is the mean over
bedroom and living-room clips (132) minus the mean over the other room types (257, apartments excluded), in points.
Positive means the left-out room types lost gain relative to the others.

| Run minus full (seed 0) | Bedroom, living room | Other types | Difference |
|---|---|---|---|
| No bedrooms or living rooms | −0.22% | −0.35% | +0.13 [+0.03, +0.24] |
| Full, seed 1 (null) | +0.15% | +0.16% | −0.01 [−0.13, +0.11] |
| Rotations only | −0.02% | −0.11% | +0.09 [−0.01, +0.20] |
| Walks only | +0.24% | +0.12% | +0.13 [+0.03, +0.23] |

- Real bedroom and living-room clips did not get worse when those rooms were left out of training (−0.22%).
- The +0.13 difference is the same size in the walks-only run, which left no rooms out.

**Held-out synthetic scenes, by room type and clip type**

Whole-frame loss on the corpus's 9 held-out scenes (72 clips), against the pretrained model (`val_by_group.py`).

| Held-out clips | Full, seed 0 | Full, seed 1 | No bedrooms or living rooms | Rotations only | Walks only |
|---|---|---|---|---|---|
| Bedroom and living room (16 clips, 2 scenes) | −10.0% | −10.0% | −9.5% | −8.8% | −9.0% |
| Other room types (56 clips, 7 scenes) | −9.6% | −9.5% | −9.5% | −9.2% | −8.0% |
| Turn-in-place clips (53) | −10.4% | −10.4% | −10.3% | −11.2% | −8.4% |
| Walking clips (19) | −7.6% | −7.5% | −7.4% | −3.2% | −7.8% |

- Leaving bedrooms and living rooms out cost 0.6 points of the 10-point gain on held-out synthetic bedrooms and
  living rooms (+0.61 ± 0.14 against the full run; the seed-1 run differs by −0.01 ± 0.13). On other rooms it cost
  nothing (+0.03 ± 0.08). The ± is over clips, and the 16 clips come from only 2 scenes.
- Leaving walking clips out cost 4.4 of the 7.6 points on held-out walking clips.

**Proposed but not run**

- More seeds for the full and leave-out designs.
- A scene-count ladder, and single-room-type runs.

## 2026-11-18: Image proxy, step 1 (real photos only)

A change of approach: the proxy method on still images, with no cameras. Code and plan are in
[src/image-proxy](../../src/image-proxy/README.md).

**Setup**

- **Pretrained model:** Stable Diffusion 1.5 inpainting, with one fixed empty prompt.
- **Task:** half of a photo is hidden (left, right, top or bottom). The score is the denoising loss on the
  hidden half, with the same noise for every model.
- **Fine-tuning:** LoRA rank 64, learning rate 1e-4, 6,000 steps of 16 photos.
- **Training photos:** 15,000 real Places365 photos per run, from 10 room categories (1,500 each). A leave-out
  run drops one category and takes 1,667 from each of the other nine.
- **Test photos:** 8,504 held-out real Places365 photos, never trained on: about 570 from each of the 10
  categories, and from 5 categories no run trains on.
- **Runs (15):** all 10 categories with 3 seeds; each category left out once; bedroom left out with 2 more seeds.

**Pilot** (one run on all 10 categories, 60 test photos per category)

| Setting | Trained categories | Never-trained categories |
|---|---|---|
| lr 1e-4, 3,000 steps | −0.32% | −0.24% |
| lr 1e-4, 6,000 steps (used) | −0.40% | −0.26% |
| lr 1e-4 with cosine decay, 6,000 steps | −0.37% | −0.27% |
| lr 3e-4, 3,000 steps | −0.22% | −0.14% |
| lr 1e-3, 3,000 steps | +1.25% | +1.07% |

**Full runs** (mean of 3 seeds, change in hidden-half loss against the pretrained model)

- Trained categories: −0.38% on average. Never-trained categories: −0.26%.
- A category's gain differs between seeds by about 0.007 points.
- The pretrained model's hidden-half loss is about 13× its visible-half loss.

**Leave-out test** (fixed before scoring)

Per test photo: the leave-out run's change minus the mean change of the three full runs, in points. Positive
means lost gain. "Test" is the left-out category's mean minus the other nine trained categories' mean, with a
95% interval from resampling photos.

| Left out | Its gain in full runs | Lost by its own test photos | Share of its gain | Test | Next most affected category |
|---|---|---|---|---|---|
| bathroom | −0.54% | +0.33 | 60% | +0.33 [+0.29, +0.36] | childs room +0.02 |
| conference room | −0.48% | +0.19 | 39% | +0.19 [+0.17, +0.21] | classroom +0.08 |
| recreation room | −0.41% | +0.17 | 40% | +0.17 [+0.14, +0.19] | conference room +0.02 |
| kitchen | −0.34% | +0.14 | 40% | +0.13 [+0.11, +0.15] | childs room +0.03 |
| bedroom | −0.33% | +0.13 | 38% | +0.13 [+0.11, +0.14] | hotel room +0.12 |
| lobby | −0.28% | +0.09 | 32% | +0.09 [+0.07, +0.10] | living room +0.02 |
| home office | −0.39% | +0.06 | 15% | +0.05 [+0.04, +0.07] | office +0.04 |
| office | −0.44% | +0.05 | 11% | +0.05 [+0.03, +0.06] | home office +0.03 |
| living room | −0.26% | +0.04 | 16% | +0.04 [+0.03, +0.05] | lobby +0.03 |
| dining room | −0.31% | +0.04 | 13% | +0.03 [+0.02, +0.05] | restaurant +0.02 |

- **Noise floor:** the same test with a full run in place of the leave-out run (30 values) has SD 0.013 and
  largest size 0.036.
- **Outcome:** all 10 are positive. 7 of 10 have an interval wholly above 0.036; office, living room and dining
  room are at 0.03–0.05.
- **Other trained categories:** unaffected in every run (within ±0.01 on average).
- **Seeds:** bedroom left out gives +0.13, +0.13 and +0.12 across three seeds.
- **Never-trained categories:** leaving bedroom out costs hotel room +0.12 (all three seeds: +0.12, +0.14,
  +0.11) and child's room +0.04. Leaving conference room out costs classroom +0.08.
- **Per photo:** a photo's change agrees across the two noise draws at 0.64; its raw score agrees at 0.997.

**Not run yet**

- Step 2: the same test with synthetic renders as the training set.
- A predictor of these per-photo effects from DINOv2 embeddings.

## 2026-11-19: Benchmark check against the image proxy

Does the coverage benchmark's score predict the image proxy's leave-out effects (entry of 2026-11-18)? No new
training runs. Code: `src/image-proxy/benchmark_check.py`.

**Setup**

- **Ground truth:** the proxy's table of 10 left-out categories × 15 test categories (gain lost, in points), and
  the same per test photo.
- **Prediction:** the benchmark's own k-NN decision (k = 5, cosine distance), with the proxy's 8,504 test photos
  as the reference and a design's 15,000 training photos as the other set. The predicted loss of a photo is how
  much further its nearest training photo gets when the category is left out.
- **Embeddings:** read from the benchmark's cache.
  - DINOv2-base, as the benchmark embeds it.
  - DINOv2 iterated: the same with the learned direction of iteration round 1 removed, as in the latest
    benchmark runs. Those runs' synthetic-to-real offsets don't apply, since both sets are real.
  - CLIP and SigLIP 2, the benchmark's other embedders.
- **Labels-only baseline:** predicts a loss for the left-out category's own photos and none elsewhere.

**Category by category** (Pearson correlation between the benchmark's table and the proxy's)

| Embedding | All 150 cells | Off-diagonal cells | Never-trained categories | Diagonal only |
|---|---|---|---|---|
| DINOv2 | 0.92 | 0.72 | 0.84 | 0.90 |
| DINOv2, iterated | 0.92 | 0.72 | 0.84 | 0.90 |
| CLIP | 0.91 | 0.68 | 0.80 | 0.89 |
| SigLIP 2 | 0.92 | 0.69 | 0.81 | 0.90 |
| Labels only | 0.73 | none | none | none |

- Bedroom left out, benchmark against proxy: hotel room +0.094 against +0.12, child's room +0.061 against +0.04,
  every other category about 0 in both.
- Rank correlation over off-diagonal cells, most of which are near zero in both tables: DINOv2 0.42, SigLIP 2
  0.18, CLIP 0.09.
- The benchmark counts 89% of the test photos as covered by the full training set.

**Photo by photo** (rank correlation across test photos, mean over the 10 leave-out runs, iterated DINOv2)

| Predictor | All test photos | Left-out category's own photos | Other categories' photos |
|---|---|---|---|
| Increase in nearest distance | 0.11 | 0.16 | 0.04 |
| Increase in margin | 0.11 | 0.17 | 0.04 |
| Covered before, not after | 0.11 | 0.14 | 0.03 |
| Share of the 10 nearest training photos from the left-out category | 0.13 | 0.18 | 0.05 |
| Labels only | 0.14 | none | none |

- The ceiling is about 0.76: a photo's leave-out effect agrees across the two noise draws at 0.59.

**Not run yet**

- Per-photo effects with more noise draws, to raise that ceiling.
- A predictor trained on the proxy's labels.

## 2026-11-19: A predictor of the leave-out effects, trained on embeddings

Can a predictor trained on the image proxy's per-photo effects beat the benchmark's untrained score? Code:
`src/image-proxy/predictor.py`.

**Setup**

- **Target:** for a test photo and a left-out category, the gain the photo loses (entry of 2026-11-18).
- **Form:** a soft version of the benchmark's nearest-neighbour score. Each training photo gets a weight for a
  test photo from their similarity; the prediction is the share of that weight on the left-out category's photos.
- **Models:**
  - share of the 10 nearest training photos, not fitted;
  - soft share, with only a temperature fitted;
  - a fitted linear metric (128 dimensions, pulled towards the embedding as it is);
  - a fitted metric plus a per-photo sensitivity.
- **Embeddings:** DINOv2, DINOv2 iterated, CLIP, SigLIP 2.
- **Test:** fitted on 5,078 test photos and nine leave-out runs; scored on the other 3,426 photos of the tenth
  run, whose left-out category the predictor never saw. Ten folds.

**Per photo** (rank agreement within the left-out category, held-out run and photos; ceiling 0.77)

| Embedding | Not fitted | Temperature fitted | Fitted metric | Fitted metric and sensitivity |
|---|---|---|---|---|
| DINOv2 | 0.17 | 0.17 | 0.17 | 0.17 |
| DINOv2, iterated | 0.17 | 0.17 | 0.17 | 0.18 |
| CLIP | 0.19 | 0.23 | 0.22 | 0.20 |
| SigLIP 2 | 0.17 | 0.23 | 0.22 | 0.20 |

**Table of categories** (correlation with the proxy's table on the evaluation photos, off-diagonal cells)

| Embedding | Not fitted | Temperature fitted | Fitted metric | Fitted metric and sensitivity |
|---|---|---|---|---|
| DINOv2 | 0.65 | 0.65 | 0.64 | 0.71 |
| DINOv2, iterated | 0.65 | 0.65 | 0.64 | 0.71 |
| CLIP | 0.64 | 0.60 | 0.61 | 0.64 |
| SigLIP 2 | 0.64 | 0.57 | 0.58 | 0.57 |

**The metric without its pull towards the embedding** (4,000 steps, learning rate 1e-2)

| Embedding | Photos and runs it was fitted on | New photos, same runs | New photos, held-out run |
|---|---|---|---|
| DINOv2 | 0.57 | 0.14 | 0.12 |
| CLIP | 0.61 | 0.13 | 0.09 |

- The fitted metric gains nothing over the embedding as it is, on any of the four embeddings.
- Freed from its pull, it fits the photos it was trained on and gets worse on new ones.
- The sensitivity term helps on the runs it was fitted on (0.21–0.24) and not on a held-out category.
- The largest step is from DINOv2 to CLIP or SigLIP 2 with a fitted temperature: 0.17 to 0.23.

**Not run yet**

- Per-photo effects with more noise draws, and more leave-out designs, before fitting again.

## 2026-11-19: Does loss depend on the training set through nearby photos? (existing runs)

A check of one assumption on the step 1 runs, with no new training: that the training photos which inform a test
photo are the ones near it in the embedding. Code: `benchmark_check.py dose`.

**Setup**

- All 85,040 pairs of a leave-out run and a test photo (10 runs × 8,504 photos).
- Per pair: the proxy's gain lost (points), and what share of the photo's 10 nearest training photos (iterated
  DINOv2, full training set) belong to the left-out category.

**Gain lost against the share of nearest training photos removed**

| Share of the 10 nearest removed | Pairs | Gain lost (points) |
|---|---|---|
| 0 | 64,822 | +0.002 |
| 0.2 | 2,652 | +0.018 |
| 0.4 | 1,100 | +0.031 |
| 0.6 | 872 | +0.056 |
| 0.8 | 984 | +0.064 |
| 0.9 | 1,272 | +0.103 |
| 1.0 | 2,806 | +0.195 |

Standard errors are 0.001–0.006. Against the increase in nearest distance it rises the same way, from +0.004
(no increase) to +0.31 (increase above 0.3).

**A local predictor**

- Three inputs per pair: the share among the 50 nearest, the share among the 10 nearest, and the increase in
  nearest distance. Linear, fitted on 5 leave-out runs.
- On the other 5 runs: correlation 0.90 over their 75 cells; per pair, Pearson 0.27 and rank correlation 0.12.

**Absolute loss against where data helps**

- A photo's loss varies with an SD of 20 points across test photos (19 within a category). The whole fine-tune
  gain is 0.34 points, and leave-out effects are 0.04–0.33.
- Across the 10 trained categories, absolute loss and the leave-out effect correlate at −0.84 (rank −0.44).
  Bathroom has the lowest loss and the largest effect.
- Per photo, the gain from the full runs correlates with the pretrained loss at −0.29, and with nearness to the
  training set (distance to the 10th nearest training photo) at +0.27.

**Not run yet**

- Leave-outs of embedding clusters instead of labelled categories, to test regions finer than a room type.
- Designs that keep random fractions of each cluster, to measure how the effect grows with the amount of data.

## 2026-11-20: How much of a category a training set needs (image proxy, step 1b)

30 more fine-tunes on real photos, to fill in between a category at 0 photos and at 1,667. Plan and analysis:
`src/image-proxy/PLAN.md`, "Step 1b" (written before scoring). Report: `/mnt/data/nathan.reilly/image-proxy/report/mix.html`.

**Setup**

- **Target:** a test photo's gap = its score under a run minus its mean score under step 1's three full runs
  (the floor), in points. A cell is one design and one test category.
- **Designs:** 15,000 photos, 6,000 steps, seed 0 each. Each reduces 3 of the 10 trained categories to 0, 50,
  200 or 800 photos; the other 7 share the rest (1,886–2,136 each). Every category is reduced 9 times.
- **Pool:** extended from 1,667 to 2,137 photos per trained category; test photos unchanged.
- **Scoring:** block a as in step 1; block b adds the photo's other two halves with new noise. All 46 models
  have both. Category numbers use both blocks; block a alone gives the same curve within 0.003.
- **Compute:** 45 tasks on the pre-emptible queue (about 61 minutes per design), 1 on the tunnel GPU.

**Gap against the number of photos of the category** (its own test photos; 95% interval over cells)

| Photos | Cells | Gap (points) | Share of the step 1 leave-out effect |
|---|---|---|---|
| 0 | 20 | +0.116 [+0.083, +0.149] | 96% [83, 114] |
| 50 | 20 | +0.102 [+0.073, +0.134] | 84% [79, 91] |
| 200 | 30 | +0.080 [+0.061, +0.100] | 66% [59, 77] |
| 800 | 20 | +0.040 [+0.028, +0.055] | 33% [27, 45] |
| 1,500 (floor) | | 0 by definition | |
| 1,886–2,136 | 210 | −0.013 [−0.015, −0.011] | |

- Half the leave-out effect is recovered at about 400 photos (log interpolation).
- Seed noise of one cell: SD 0.012 points.
- Categories above the floor's amount fall below the floor: −0.011 at about 1,900 photos, −0.014 at about 2,100.
- At 0 photos single categories differ from step 1: office +0.12 and +0.15 against +0.05 (home office was
  reduced in both designs); kitchen +0.07 and +0.09 against +0.14 (unexplained).

**Do reductions add up?** Each cell predicted as the sum over the design's three reduced categories of step 1's
leave-out effect on the test category, times the share remaining at that count (shares fitted on the other half
of the designs).

| Cells | n | Correlation | Slope |
|---|---|---|---|
| All | 450 | 0.88 | 0.89 |
| A reduced category's own | 90 | 0.89 | 0.81 |
| A trained category at full share | 210 | 0.46 | 0.31 |
| A never-trained category | 150 | 0.73 | 0.73 |

**Predicting the gaps from embeddings alone** (`mix_predictor.py`; no labels, no proxy run of the design)

- **Soft count:** n(x, S) = sum over training photos of exp(−cosine distance / tau). Prediction =
  a · [log(eps + n(x, floor set)) − log(eps + n(x, design set))] + b; tau and eps from small grids.
- **k-NN:** change in distance to the 5th nearest training photo, one fitted scale.

| Fitted on → tested on | Embedding | Predictor | Cells | Photos | Photos of reduced categories |
|---|---|---|---|---|---|
| Leave-outs → mixed designs (450 cells) | DINOv2, iterated | soft count | 0.93 | 0.40 | 0.45 |
| | DINOv2, iterated | k-NN | 0.85 | 0.32 | 0.35 |
| | CLIP | soft count | 0.92 | 0.41 | 0.48 |
| | SigLIP 2 | soft count | 0.92 | 0.41 | 0.48 |
| Mixed designs → leave-outs (150 cells) | DINOv2, iterated | soft count | 0.93 | 0.34 | 0.50 |
| | DINOv2, iterated | k-NN | 0.91 | 0.32 | 0.48 |
| | CLIP | soft count | 0.89 | 0.35 | 0.53 |
| | SigLIP 2 | soft count | 0.90 | 0.35 | 0.53 |

- Plain DINOv2 equals iterated DINOv2 to two decimals.
- Against the label-based sum on the mixed designs' cells: 0.93 against 0.88 over all cells, 0.86 against 0.73
  on never-trained categories, 0.66 against 0.46 on full-share categories, 0.89 for both on reduced categories.
- Office at 0 with home office at 200: observed +0.153, soft count +0.137, label-based sum +0.083.

**Reliability of one photo's gap** (correlation across a category's test photos, reduced or left-out categories)

| Comparison | Step 1 leave-outs | Mixed designs |
|---|---|---|
| Same halves hidden, two noise draws | 0.45 | 0.41 |
| Block a against block b (different halves) | 0.10 | 0.10 |
| A side half against the top or bottom half | 0.13 | 0.10 |
| A half against the opposite half | 0.00 | 0.01 |

- A photo's gap belongs to the photo and the hidden half together. Averaged over all four halves its
  reliability is about 0.19.

**Not run yet**

- Per-photo labels and a predictor at the level of a photo and its hidden region (embedding the hidden crop).
- Leave-outs of embedding clusters instead of labelled categories.
- Step 2: synthetic renders as the training set, with a floor rerun at the renders' count.

## 2026-11-24: Control embeddings, and designs not tied to room types (image proxy, step 1c)

Two tests of the problem statement in `docs/PLAN.md`: does predictor accuracy tell a useless embedding from a
useful one, and does the predictor hold when training sets differ by region of the embedding and not by room
type? Plan and analysis: `src/image-proxy/PLAN.md`, "Step 1c" (written before scoring). Report:
`/mnt/data/nathan.reilly/image-proxy/report/noise.html`.

**Setup**

- **Predictor:** the soft count of `mix_predictor.py`, unchanged.
- **Control embeddings** (`control_embeddings.py`): 16 random numbers; the colour of the 50th pixel of the
  photo file; mean colour; an 8 × 8 thumbnail. Euclidean distance.
- **Noise-field designs** (`noise_designs.py`, 26 fine-tunes): independent noise per pool photo, averaged over
  the 15-nearest-neighbour graph (iterated DINOv2) 8, 20, 50 or 150 times; keep 15,000 of the 21,370 pool
  photos with weight exp(contrast × field), contrast 1.5 or 4; 3 draws each, plus 2 uniform draws.
  A field taken directly in the 768-dimensional space was nearly independent between nearest neighbours
  at every length scale, so it was not used.
- **Regions:** 40 k-means clusters of the 8,504 test photos (81 to 725 photos each). A cell is one design and
  one region.
- **Compute:** 26 tasks on the pre-emptible queue, all started at once, 62 minutes.

**Control embeddings on the earlier runs** (fitted on 10 leave-outs, tested on 30 mixed designs; 450 cells)

| Embedding | Cells | Photos |
|---|---|---|
| DINOv2, iterated | 0.93 | 0.40 |
| 8 × 8 thumbnail | 0.27 | 0.07 |
| Mean colour | 0.31 | 0.03 |
| Colour of the 50th pixel | 0.14 | 0.01 |
| Random vectors (9 draws) | −0.03 to +0.11, SD 0.04 | 0.00 |

**Uniform draws** (2 designs, no field)

- Mean gap +0.007 points. SD of a region cell 0.015 and of a room-type cell 0.011, the same as seed noise
  alone (0.015 and 0.012).

**Noise-field designs** (24 designs; every predictor fitted on the 40 earlier runs only, nothing refitted;
correlation with the measured gaps)

| Predictor | Region cells | Room-type cells | Photos | Regions at 8 steps | 20 | 50 | 150 |
|---|---|---|---|---|---|---|---|
| DINOv2, iterated, soft count | 0.87 | 0.91 | 0.32 | 0.77 | 0.79 | 0.89 | 0.92 |
| CLIP, soft count | 0.88 | 0.89 | 0.33 | 0.81 | 0.81 | 0.90 | 0.91 |
| SigLIP 2, soft count | 0.88 | 0.90 | 0.33 | 0.80 | 0.81 | 0.91 | 0.92 |
| DINOv2, iterated, distance to 5th nearest | 0.74 | 0.79 | 0.24 | 0.48 | 0.61 | 0.81 | 0.78 |
| Room-type counts (labels) | 0.73 | 0.86 | 0.25 | 0.55 | 0.52 | 0.78 | 0.80 |
| 8 × 8 thumbnail | 0.28 | 0.24 | 0.06 | 0.13 | 0.24 | 0.36 | 0.32 |
| Mean colour | 0.26 | 0.26 | 0.03 | 0.12 | 0.22 | 0.22 | 0.38 |
| Colour of the 50th pixel | 0.16 | 0.16 | 0.01 | 0.12 | 0.13 | 0.15 | 0.26 |
| Random vectors | 0.00 | 0.00 | 0.00 | −0.03 | −0.04 | 0.02 | 0.02 |
| Highest the cell noise allows (estimate) | | | | 0.86 | 0.90 | 0.96 | 0.96 |

- The fields were built in DINOv2's neighbour graph, which favours DINOv2 here; CLIP and SigLIP 2 still match it.

**Gap against the predictor's input** (drop in the log soft count of nearby training photos, floor set to
design set; mean gap of the photos in each bin, points)

| Drop | 8 steps | 20 | 50 | 150 |
|---|---|---|---|---|
| about −0.2 (more than the floor) | −0.009 | −0.011 | −0.015 | −0.016 |
| 0 | +0.005 | +0.006 | +0.006 | +0.004 |
| 0.4 | +0.041 | +0.031 | +0.036 | +0.041 |
| 0.6 | +0.061 | +0.053 | +0.059 | +0.077 |
| 1.0 | +0.076 | +0.072 | +0.079 | +0.117 |
| above 1.2 | +0.129 | +0.150 | +0.181 | +0.186 |

**Not run yet**

- A predictor with more than one neighbourhood width (the 150-step designs lose more than the single width predicts).
- Gradient-based attribution scored on the same 66 runs.
- Step 2: synthetic renders as the training set.
