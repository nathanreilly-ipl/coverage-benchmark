# Predicting STDM performance from a synthetic set

*Research report, 2026-11-06. Toy experiments: [src/research-code/](../../src/research-code/).
No package code was changed.*

## The question

The coverage benchmark scores how well renders of a synthetic set cover real interior photos in
DINOv2, CLIP or SigLIP 2 space. A person's covered/uncovered ratings check that score. Those
ratings measure what *looks* alike, not what the spatio-temporal diffusion model (STDM) needs.

The question is how to get a measurement that does track the STDM. Given a synthetic set S and a
real reference R, predict how well an STDM trained on S does on R, per reference item and
overall, with a stated confidence. That predictor could stand in for the benchmark. Or it could be
the ground truth the benchmark is checked and tuned against.

## Summary

1. **Build a ladder of measurements, each calibrated against the one above.**
   - **Cheap scores:** embedding k-NN coverage, facet counts, coverage in a proxy model's own
     feature space.
   - **A proxy NVS model:** fine-tuned on subsets of S and scored on real posed clips.
   - **The STDM itself:** run on a handful of sets.

   This is the standard multi-fidelity setup (Kennedy & O'Hagan 2000). LLM pretraining uses the
   same structure for data-mixture decisions (RegMix, DataDecide).
2. **Use a per-item loss gap as the ground truth.**
   - **The loss:** the *conditional denoising loss* is the diffusion model's own training loss,
     evaluated on a held-out real clip. Noise the clip's target frames to a chosen level, then
     ask the model to predict that noise, given the input view(s) and the target cameras. For a
     flow-matching model such as Wan, it predicts a velocity instead of the noise. The squared
     error of that prediction is the loss.
   - **Why it fits:** it needs one forward pass and no sampling. Weighted suitably across noise
     levels, it is a bound on the model's likelihood of the real target.
   - **The gap:** for each real clip, compare that loss for a proxy fine-tuned on S against the
     same proxy fine-tuned on a matched amount of real data. This is the counterpart of the
     benchmark's ceiling (§1.2).
   - **How to measure it:** use fixed noise draws, so every model sees the same ones, and split
     it into regions visible in the input and regions that have to be hallucinated.
   - **Why continuous:** small-scale data decisions transfer best when measured with continuous
     likelihood metrics (DataDecide; Khaddaj et al. 2025).
3. **One proxy run labels every reference item.**
   - **Terms:** a *design* is one version of the synthetic training set, e.g. the full set, or the
     set without bedrooms. A *run* is one fine-tune of the proxy on one design.
   - **What a run gives:** scoring a run on the whole real reference gives every clip a gap for
     that design. Ten designs give each of 1,000 clips ten gaps: 10,000 labelled (clip, design)
     pairs. Counted per set, the same ten runs give only ten data points.
   - **What is fitted on the labels:** a classifier, P(uncovered | cheap features of that clip
     under that design). The features are:
     - **the clip's margins in several spaces:** the benchmark's per-photo margin, i.e. distance
       to the nearest synthetic image over the photo's k-NN radius, computed in DINOv2, CLIP,
       SigLIP 2 and the proxy's own features;
     - **its facet counts:** how many synthetic scenes share its room type, its lighting, its
       facet pairs and so on.
   - **Validation:** check it on held-out *designs*.

   It turns the benchmark's yes/no decision into a calibrated probability. Worked example in
   §2.3; how to get facet counts in §5.3.
4. **Proxies rank synthetic sets more reliably than they size gaps.** In the toy experiments,
   proxies with different architectures ordered nine synthetic designs almost exactly as a bigger
   pretrained target did (ρ 0.93–1.0). They disagreed with it on gap size by up to 4×, and on
   which items were uncovered (ρ 0.62–0.77).
   - **Fit mattered more than shared pretraining.** The proxy pretrained like the target, but
     under-trained, agreed least and made everything look covered.
   - **Whether facets compose varied with the model:** the gap with every facet pair present but a
     third of the cells ranged from 0.02 to 0.63.

   So the proxy should match the STDM as closely as is known, and be trained to convergence. The
   first question for the team is still whether the STDM is fine-tuned from a pretrained video
   model.
5. **Scope: the static scene only.** Camera trajectories, time and human motion are built on top
   of the scene and are handled separately. The scenes are the large, long-tailed part, so this
   report asks how predictable the *static scene* is.
   - Reconstruction models trained on non-semantic procedural scenes reach real-data quality
     within 1–3.5 dB (MegaSynth, LRM-Zero). Scene content matters mostly where it must be
     hallucinated, so score the regions the input view can't see.
   - Score view pairs as far apart as the STDM is asked to look (§5.4).
6. **The STDM's own data may be bottlenecked on scenes.** The `v4_100k` manifest in
   `4dgs-infinigen-composition` has 100,000 videos from **8 distinct Infinigen scenes**, 194
   human assets and four trajectory types. If that is the training set, the number of distinct
   scenes is the first axis to measure with a proxy (§8).
7. **Budget.**
   - Small proxies rank data like the target about 80% of the time pairwise (DataDecide), and
     rankings can flip with compute (Goyal et al. 2024).
   - With a proxy–STDM correlation of 0.8 across sets, about 9 STDM evaluations show the proxy
     beats chance, and about 24 show ρ > 0.5 (experiment 4).
   - A facet-structured regression needs far fewer proxy runs than a per-group datamodel. In
     experiment 3 it did as well from 8 runs as the datamodel did from 64.

## 1. What to predict

### 1.1 What the synthetic set controls, and what is in scope

STDM performance on a real clip depends on three things the synthetic set controls, and on what
pretraining already supplies:

| Factor | Example | In scope here? |
|---|---|---|
| Scene coverage | Are this room's layout, parts and materials, and their combinations, in S? | **Yes.** This is what the benchmark measures |
| Conditioning coverage | Are inference-time camera trajectories, time horizons (how far ahead in time a target frame is) and human motions in S? | No. These are built on top of the scene and handled separately |
| Domain gap | Render vs photo appearance, mostly uniform across items | Only as a nuisance: comparisons are set up so it cancels (§1.5) |

So the question is how predictable a real *static scene* is, from one view, to a model fine-tuned
on S. The reference can be static multi-view data, and the proxy can be fine-tuned on static
renders of the scenes.

### 1.2 The quantity

For a proxy P, a training budget B and a reference item i (a posed real clip: the input view(s),
then target cameras and times):

- **ℓᵢ(S)** is P's conditional denoising loss on i's targets after fine-tuning on S, computed
  as follows:
  1. Encode the target frames to latents x₀.
  2. Draw noise ε and a noise level t, and form xₜ.
  3. Run the model on xₜ, conditioned on the input view(s), the target cameras and times.
  4. Take the squared error of its prediction of ε (or of the velocity, for flow-matching models
     such as Wan).

  It is averaged over a fixed set of noise draws and timesteps. Every model sees the same draws
  (common random numbers), so differences between models are not swamped by sampling noise.
  Weighted across t it is the diffusion ELBO, a bound on the model's log-likelihood of the real
  target. Kept per latent pixel, it can be averaged within masks.
- **gapᵢ(S) = log ℓᵢ(S) − log ℓᵢ(R′)**, where R′ is a matched amount of real clips disjoint from
  the reference. This is the counterpart of the benchmark's ceiling: what a set from the reference
  distribution achieves. Where no such real training data exists (dynamic humans, say), compare
  designs with each other instead: gapᵢ(S₁) − gapᵢ(S₂).
- **gainᵢ(S) = log ℓᵢ(P₀) − log ℓᵢ(S)**, where P₀ is the pretrained proxy before fine-tuning.
  A negative gain means fine-tuning on S eroded what the pretrained prior already did well,
  which is the risk the earlier conversation raised for off-distribution renders.

Report each of these in two splits:

- **Visible vs hidden pixels.** Co-visibility masks come from the reference's depth and poses.
  Content coverage should mostly move the hidden part.
- **Timestep bands.** High noise reflects layout and semantics; low noise reflects texture.
  Georgiev et al. (2023) show diffusion features form in narrow timestep windows, and attribution
  at distant timesteps is nearly uncorrelated.

At set level, report the mean gap, and the share of items whose gap exceeds τ. Set τ from seed
noise (about three seed SDs). That share is the counterpart of the benchmark's coverage.

### 1.3 Why loss rather than samples

- **Cost and variance:** loss needs no sampling, so it is cheap. It is continuous, and with
  common random numbers its variance is low.
- **It is the training objective itself.**
- **Evidence from data decisions:** in LLM work, continuous likelihood metrics predict
  large-scale outcomes at around 0.01% of target compute (DataDecide). Proxy losses correlate with
  large-model losses even where the proxy's accuracy is at chance (Khaddaj et al. 2025).
- **Caveat:** raw likelihood confuses "simple" with "covered" (Nalisnick et al. 2019; Goodier &
  Campbell 2023). Taking the ratio to R′ removes each item's own complexity.

Sample-based checks still matter, on a subset, to confirm that the loss tracks what people see:

- masked PSNR/LPIPS on visible regions;
- FID/FVD with DINOv2 features on far views;
- camera-pose error;
- MEt3R consistency.

### 1.4 The same items on both sides

The benchmark's reference is Places365 photos, and no NVS proxy can be scored on single photos.
Both need one **posed real reference**:

- keyframes of each clip become an `image-manifest-v1` reference for the benchmark (one to three
  frames per clip);
- the clips themselves are the proxy's test set.

Then every reference item has both a benchmark margin and a proxy gap, and the two can be compared
item by item.

### 1.5 Domain gap versus coverage

Proxy gaps include render-vs-photo effects, which the benchmark's adaptation removes on purpose.
Two kinds of comparison keep the domain gap out:

- **Ranks within a set:** a uniform domain offset cancels.
- **Differences between designs from the same generator:** gapᵢ(S without bedrooms) − gapᵢ(S)
  cancels the renderer. This is exactly what `coverage-bench ablate` measures on the benchmark
  side, so the two ablations can be compared item by item.

## 2. Approaches

| Family | What it gives | Cost per synthetic set | Evidence | Main risk |
|---|---|---|---|---|
| A. Retrain the proxy on designed subsets | Per-item and per-facet effects, with seeds | One proxy run (or one per seed) | DataComp, DataDecide, RegMix, Khaddaj et al. | Proxy ≠ STDM; compute |
| B. Model-aware cheap scores (no retraining) | Per-item coverage in the proxy's own feature or gradient space | One pass of feature extraction | Deng & Zheng 2021; LESS; TRAK | First-order only; timestep bias |
| C. Surrogates fitted on proxy runs | Calibrated P(uncovered) per item; set-level prediction with intervals | Zero once fitted | RegMix; datamodels; conformal prediction | Only valid inside the designs it saw |
| D. Simulator optimisation | Generator settings that lower proxy loss | Many runs | AutoFlow, Learning to Simulate, Meta-Sim, Task2Sim | Optimises the proxy's quirks |
| E. Multi-fidelity link to the STDM | STDM prediction with error bars | A few STDM evaluations in total | Kennedy & O'Hagan; FABOLAS; Yen et al. 2025 | Needs eval access |

### 2.1 A: retrain the proxy on designed subsets

The direct measurement. Four designs:

- **Leave one facet value out** (no bedrooms, no tiled floors, no dim lighting):
  - **Strengths:** interpretable, and costs one run per facet value. Its benchmark counterpart
    already exists (`coverage-bench ablate`).
  - **Weakness:** it measures one-at-a-time effects only. In experiment 3, adding them up predicts
    random half-subsets poorly (§6.4), because removing half the groups is far from removing one.
- **Subsampling curves per cell** (the earlier conversation's suggestion): train at several rates
  and fit error against each cell's training count.
  - **What it tells you:** the slope says whether more data in that cell still helps, which is
    more useful than a yes/no "covered".
  - **The expected shape** is log-linear (Udandarao et al. 2024: performance linear in log
    concept frequency, across 34 models and 4,029 concepts).
  - **Transfer between cells:** unfilled cells next to filled ones show how far the model
    transfers.
  - **Limit:** each cell needs enough real test items, so keep the axes few and coarse.
- **Random-subset datamodels** (Ilyas et al. 2022): a linear model per reference item over which
  groups are included.
  - **At example level** this needs about 10⁵ retrainings, which is out of reach.
  - **At group level** with G groups it needs a few runs per group (§6.4).
  - **What it gives:** a full influence matrix, group → reference cell, which answers the diner
    question directly: does "restaurant" help "diner"?
- **Facet-mixture regression** (RegMix style): regress each cell's outcome on facet-level shares,
  shared across cells. Typical terms are the cell's own share, the shares of its room type and its
  style, and total diversity.
  - **Why it's cheap:** it has few parameters, so it needs few runs.
  - **Interactions** can be added where the data show them.
  - **Evidence:** RegMix ranked unseen mixtures for a 1B model at Spearman 0.97 from 512 runs of a
    1M-parameter proxy (on loss).

### 2.2 B: score sets without retraining

These use one pretrained (or briefly warmed-up) proxy and no per-set training. They are what
could stand in for DINOv2 inside the benchmark.

- **The proxy's features as the embedding.** k-NN coverage over activations of the pretrained
  proxy, e.g. a mid-depth DiT block at a mid timestep, conditioned on the camera.
  - Deng & Zheng (2021): the Fréchet distance in a classifier's own penultimate features predicts
    its accuracy on a new test set at Spearman ≈ −0.91.
  - In experiment 1 it was the best set-level predictor, but not the best per item.
- **Gradient features** (TracIn, TRAK, LESS): each item's loss gradient through a briefly
  warmed-up LoRA, randomly projected and normalised. A reference item's coverage is its
  similarity to the synthetic items.
  - LESS: targeted selection with these features beats embedding and lexical similarity, which
    were at or below random (MMLU: random 46.5, embedding 45.0, LESS 50.2). Selections made with
    a 7B model transferred to 13B.
  - Fine-tuning from a pretrained model behaves much like a kernel method (Malladi et al. 2023).
    So the linear approximation is most trustworthy in exactly the STDM's likely regime:
    fine-tuning a video prior.
  - Diffusion-specific care: gradient norms vary with timestep and make some samples look
    influential everywhere (Xie et al. 2024). Unprincipled design choices beat TRAK's defaults
    (D-TRAK), and K-FAC influence beats both (Mlodozeniec et al. 2025). Normalise per timestep
    and check against retraining.
- **Zero-shot loss of the pretrained proxy on the reference.** This shows what the prior already
  handles. It doesn't depend on S, so it is a weight rather than a coverage score: synthetic
  coverage matters most where zero-shot loss is high.
- **KNN-Shapley** (Jia et al. 2019) **and LAVA** (Just et al. 2023) give per-item data values
  from a k-NN or OT distance. They inherit the embedding's biases, so they help only once the
  space is validated.

The data-selection literature has a warning here. Choosing data by embedding similarity to the
target often does *worse than random* (DsDm; LESS). FID-type metrics follow the encoder's
ImageNet classes (Kynkäänniemi et al. 2023). Embedding coverage is a hypothesis to test, not a
measurement.

### 2.3 C: surrogates with a confidence

This is the "model that predicts coverage with some confidence".

- **Per item:** a classifier for P(gapᵢ > τ).
  - **Inputs:**
    - the k-NN margin in each space (DINOv2, CLIP, SigLIP, proxy features);
    - facet counts for the item's labelled facets (§5.3);
    - zero-shot proxy loss.
  - **Labels:** from proxy runs. Every run labels every reference item, so a few runs give
    thousands of labels.
  - **Example:** one real clip, a kitchen with dim light, under three designs. The margin and
    facet columns are computed against that design's renders; the label comes from that design's
    run:

    | Clip | Design | DINOv2 margin | Proxy-feature margin | Kitchen scenes in design | (kitchen, dim) scenes | Gap (label) |
    |---|---|---|---|---|---|---|
    | #317 | full | 0.9 | 0.8 | 3 | 1 | 0.05 |
    | #317 | without kitchens | 1.4 | 1.6 | 0 | 0 | 0.62 |
    | #317 | 2 scenes | 1.2 | 1.1 | 1 | 0 | 0.40 |

    (Illustrative numbers.) The same clip's label moves between designs while its features move
    with it, and that co-variation is what the classifier learns from. Designs that all look
    alike add rows but little information, so vary them along the facets.
  - **Validation:**
    - Cross-validate by holding out whole designs, not items, because items within a run are
      correlated.
    - Calibrate with isotonic regression, and report reliability diagrams.
    - Use conformal intervals for the regression version.
  - **What changes in the benchmark:** its yes/no decision becomes a calibrated probability, and
    its threshold is set by the proxy instead of by k.
- **Per set:** a Gaussian process (or a bootstrap ensemble of the facet regression) over facet
  histograms and cheap scores. It predicts set-level proxy performance with posterior variance.
  The variance doubles as an acquisition function: run the proxy next where the surrogate is
  least sure.
- **Scope:** both are only valid inside the range of designs they were fitted on. A set unlike
  any training design needs a proxy run.

### 2.4 D: simulator optimisation

The same machinery can tune the generator instead of only scoring it.

- **AutoFlow** tunes the rendering hyperparameters (layers, motions, textures) of a simple 2D
  flow-data generator directly on Sintel error. Four AutoFlow examples gave RAFT a lower
  Sintel.final error than 22,872 FlyingChairs examples.
- **Learning to Simulate**, **Meta-Sim** and **Task2Sim** learn simulator parameters from
  downstream reward or from a feature-space distribution match.
- **Mayer et al. (2018)**, for flow and disparity:
  - data "does not have to be realistic";
  - texture diversity matters;
  - complex lighting does not necessarily help;
  - simulating the target camera's flaws does help.
- **Sim2Real predictivity** (Kadian et al. 2020): sim-vs-real rank correlation of 9 navigation
  models was 0.18 with default settings and 0.844 after removing a simulator exploit. A proxy can
  rank systematically wrong until its exploitable artefacts are found. Infinigen's texture,
  lighting presets and camera paths are candidates for such artefacts.

This is the eventual use, not the first step.

### 2.5 E: linking the proxy to the STDM

Co-kriging writes the STDM's score as f_STDM(S) = ρ · f_proxy(S) + δ(S), with Gaussian-process
priors on both. A few STDM evaluations fit ρ and δ, and every later proxy run then predicts the
STDM with an interval. FABOLAS (subset size as a fidelity) and Yen et al. (2025, multi-fidelity,
multi-scale data mixtures) are cost-aware versions.

Without eval access, the proxy→STDM link has to be assumed. Two proxies with different inductive
biases make the assumption testable in part. Conclusions they agree on are more likely properties
of the data than of one model.

In the toy, the parts that agreed across models were the design *rankings*. Gap sizes and
per-item calls agreed much less (§6.3).

### 2.6 Facets, combinations and the diner

**What a facet is.** A facet is one attribute axis describing a scene, with a few discrete
values, chosen so that facets combine freely.

- **Versus a category tree:** a tree files a scene under one node (Restaurant → Diner). Facets
  describe it as a tuple. A diner is *function* = restaurant, *style/era* = 1950s, *floor* =
  checkered tile, *seating* = booths, *density* = crowded, *lighting* = warm artificial.
- **"Diner" is a combination, not a node.** Asking whether it is covered becomes asking whether
  those values, and their combinations, are covered. The term comes from library science
  (faceted classification).
- **What makes a good facet:**
  - a few values each, because the number of combinations multiplies;
  - easy for a person or a VLM to check on a real photo ("is the floor tiled?");
  - readable from generator metadata on the synthetic side;
  - plausibly something the model's prediction depends on.
- **Candidates for interiors:**
  - room function;
  - style or era;
  - size and layout (single room, open plan, corridor);
  - clutter density;
  - dominant floor and wall materials;
  - window and daylight;
  - lighting;
  - the object categories present (a multi-valued facet).
- **In the toys,** the facets were room type × style × lighting.

Facets are chosen by people, so they can only describe the failures someone thought of. The proxy
measures which facets matter, and embeddings find failures no facet describes.

Whether a 1950s diner is covered by "restaurant + living room" depends on how the model
composes. The literature says composition is real but conditional:

- **Okawa et al. (2023)** trained diffusion models on synthetic concept combinations. Success on a
  composition is roughly the *product* of the per-concept successes, so it emerges suddenly, and
  rare concepts need much more training before they compose.
- **Uselis et al. (2025):** diversity of combinations drives compositional generalisation, not
  data volume. With linearly factored representations, two combinations per concept value are
  enough, but DINO and CLIP are only partly linear.
- **Lippl & Stachenfeld (2025, kernel theory):** such models can only add up values for
  combinations seen in training. Biases in the data cause "memorisation leak" and "shortcut bias".
- **Liang et al. (2024):** diffusion models learn factorised representations that compose well
  but interpolate poorly to unseen *values* of a factor.
- **Wiedemer et al. (2025):** CLIP's accuracy on object pairs never seen together is predicted by
  each object's individual frequency in pretraining.
- **Kamb & Ganguli (2025):** locality and equivariance make convolutional diffusion outputs
  "patch mosaics" of training patches. So coverage of *local* statistics may matter more than
  coverage of whole images.

So facets are the right unit, but whether a model composes them is a measured property of the
model, not an assumption. The toy agrees. With every facet pair present but only a third of the
cells, the gap ranged from 0.02 to 0.63 across four models (§6.3), and the biggest, best-fit model
composed least.

On the diner itself, every toy model was helped by restaurant data and not by bathroom data, as
the user expected. But the diner stayed well short of covered even with every other cell present.
That is why the proxy must resemble the STDM, and why a design that holds out combinations (§2.1)
is worth its runs.

## 3. Choosing the proxy

### 3.1 Requirements

1. Same conditioning as the STDM (number of input views, camera and time queries) and the same
   output.
2. Same initialisation family. If the STDM starts from a real-video model, so does the primary
   proxy (§3.4 covers the neutral one).
   - **The reasoning:** real-video pretraining supplies photorealism and much of the scene prior,
     so a from-scratch proxy would credit synthetic data with what pretraining provides.
   - **The evidence:** CameraCtrl reports that camera data with appearance close to the base
     model's works best.
   - **What the toy couldn't show:** whether pretraining shrinks coverage gaps. Its pretraining
     didn't (§6.3), but it was far poorer than real video. Measure this with the gain metric
     (§1.2).
3. Trained close to its in-distribution floor at the chosen budget. An underfit proxy makes
   everything look covered. In the toy, a proxy with twice the target's in-distribution error
   showed gaps a quarter of the target's size, and agreed with it least (§6.3).
4. Cheap enough for 20–100 fine-tunes, so LoRA or adapter fine-tuning of a model around 1B
   parameters.
5. A second proxy with a different inductive bias and a neutral prior, as the check in §2.5
   and §3.4.

### 3.2 Candidates

Condensed from a survey of READMEs, model cards and papers (November 2026). NC means
non-commercial.

| Model | Conditioning → output | Base | Dynamic / humans | Fine-tuning | Licence | Synthetic data in training |
|---|---|---|---|---|---|---|
| [ReCamMaster](https://github.com/KwaiVGI/ReCamMaster) | Source video + new camera path → re-shot video | Public version on Wan2.1-T2V-1.3B | Yes, animated humans | Camera encoder + 3D attention only; 10K steps in the paper | Code MIT; weights tagged Apache-2.0 | **Only UE5: 136K videos (13.6K scenes × 10 cameras, 40 environments, 66 characters)** |
| [Wan2.1-Fun Control-Camera](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-14B-Control-Camera) | Image + camera → video | Wan2.1 1.3B or 14B | General video | LoRA via VideoX-Fun | Apache-2.0 | Not stated |
| [AC3D](https://github.com/snap-research/ac3d) | Text + camera → video | CogVideoX-2B/5B ControlNet | Yes | 8×A100 for 1–2 days | Snap NC | RealEstate10K |
| [CameraCtrl](https://github.com/hehao13/CameraCtrl) | Image or text + cameras → video | AnimateDiff / SVD | Weak | Adapter; 32 A100 for 40 h (I2V) | Apache-2.0, "academic use" | RealEstate10K |
| [SEVA](https://github.com/Stability-AI/stable-virtual-camera) | Any number of posed views → frames | SD 2.1 (image) | Static; humans degrade | No official training script | NC, outputs too | Not verified |
| [GEN3C](https://github.com/nv-tlabs/GEN3C) | Images/video + 3D cache → video | Cosmos-Predict1, 7B | Yes | Training code not verified | NVIDIA Open Model Licence (commercial OK) | Kubric4D (3K scenes) |
| [Uni3C](https://github.com/alibaba-damo-academy/Uni3C) | Image + cameras (+ SMPL-X motion) → video | Wan2.1-I2V-14B | Yes, human motion control | 64 H100 for 40 h; inference code only | Apache-2.0 | TartanAir |
| [GCD](https://github.com/basilevh/gcd) | Monocular video + camera → video | SVD | Dynamic, but fails on moving humans | 7×A100 for ~3 days | NC | **Only Kubric-4D / ParallelDomain-4D** |
| [MVSplat](https://github.com/donydchen/mvsplat) / [DepthSplat](https://github.com/cvg/depthsplat) | 2–12 posed views → 3DGS | From scratch | Static | One 80 GB GPU (MVSplat) | MIT | — |
| [LVSM](https://github.com/Haian-Jin/LVSM) | 2–4 posed views → images | From scratch, ~171M | Static | 64 A100 for 3–7 days | CC BY-NC-SA | — |
| [Aether](https://github.com/OpenRobotLab/Aether) | Image/video → video + depth + cameras | CogVideoX-5B | Yes | 80 A100 for 2 weeks; inference code only | MIT | **Only game captures** |

CAT3D, CAT4D and 4DiM have no released code or weights.

### 3.3 Recommendation

- **Primary proxy: a camera-controlled Wan2.1-1.3B.**
  - Take ReCamMaster if the STDM re-renders a video along a new path; take Wan2.1-Fun
    Control-Camera if it goes from an image and cameras to a video. Which one is a question for
    the team (§8.1).
  - ReCamMaster is the closest published analogue of the STDM's setup: a real-video prior,
    fine-tuned only on rendered multi-camera videos, and evaluated on real video.
  - Its paper already contains a coverage measurement made on a proxy-like model. A low-diversity
    subset (1 environment, 20 trajectories) generalised worse to real video: FID 69.4 vs 57.1,
    FVD 179 vs 123.
  - Since only the static scene is in scope, fine-tune on static renders of the scenes, e.g.
    walkthroughs without the 4DGS humans. Or keep the composition videos, but hold the
    trajectory and human mix fixed across designs, so designs differ only in scenes.
- **Second proxy: a prior-neutral model** (§3.4).
  - **What it is:** a smaller model that does predict unseen content, pretrained on
    domain-randomised Infinigen scenes instead of real video, then fine-tuned on the same designs.
    For example, a low-resolution LVSM-style regressor or a small video diffusion model.
  - **What it gives:** a measure of what S covers by itself. It disagrees with the primary on
    purpose: whatever only the primary shows comes from the real-video prior.
  - **Why not MVSplat or DepthSplat:** they are cheap and MIT-licensed, but they render only what
    the input views show, so they can't score the unseen regions where scene coverage shows up.
    They remain a check on visible-region geometry only.
- **Also viable now:** SEVA. It is static-only and takes any number of posed views, which is fine
  for a scene-only question. But its weights and outputs are non-commercial, and it has no
  official training script.
- **Not suitable as proxies:**
  - CAT3D, CAT4D and 4DiM are closed.
  - Uni3C (14B) and Aether are too heavy for many runs.

### 3.4 Pretraining skew

A pretrained proxy arrives already covering some scenes, before it sees any of S. That is not
contamination to remove. Whether you want it depends on the question:

| Question | Prior the proxy should have | Use |
|---|---|---|
| What does S cover by itself? | Neutral | Ground truth for *validating the benchmark*, which also looks only at S against the reference |
| Where will the STDM fail? | The STDM's own (real video, if that is how it is initialised) | *Predicting the STDM*. Its prior covers some scenes for real, so generating them would be wasted effort |

**A neutral prior: pretrain on domain-randomised scenes.** Infinigen can generate them with the
same assets and renderer, room semantics off, and random placement, materials and lighting. This
is the MegaSynth / Zeroverse recipe. Such data teaches geometry and camera handling but not how
to hallucinate unseen content (LRM-Zero's gap to semantic training grows as views get sparser).
That is the split wanted here: 3D skills from pretraining, scene predictability from S. It also
gives the proxy enough skill to fit well, which matters because an under-trained proxy hides gaps
(§6.3). Two caveats:

- **It is neutral only along what it randomises away.** Random placement removes room function,
  co-occurrence and layout priors. Whatever the pretraining varies widely (materials, lighting,
  object shapes) is credited to pretraining, not to S. So keep the pretraining flat or absent
  along the facets S is to be measured on.
- **Random is still a prior:** "objects don't go together". Fine-tuning has to unlearn it, but it
  is the same baseline for every design, so differences between designs stay clean.

**With either prior, measure the skew and difference it out:**

- **Zero-shot loss by facet cell.** The pretrained proxy's loss on the reference, before any
  fine-tuning, broken down by facet cell, *is* the skew. Flat across cells means the prior is
  neutral along those facets.
- **Comparisons between designs on one pretrained model:** "S" against "S without kitchens" shares
  the prior, so the difference is what kitchens in S contribute *given* that prior.
- **A control design:** fine-tune on randomised scenes only. Gaps measured relative to this
  control are attributable to S's content.

**Run both priors on the same designs.** Each reference item then reads as one of four cases:

| Real-prior proxy | Neutral proxy | Reading |
|---|---|---|
| uncovered | uncovered | A real gap S has to fill: top priority |
| covered | uncovered | Pretraining covers it; S needn't |
| uncovered | covered | S covers it, but the effect doesn't survive into the pretrained model (fine-tuning conflicts with the prior): investigate |
| covered | covered | Fine |

## 4. Real evaluation data and metrics

### 4.1 Data

| Dataset | Indoor | People / dynamics | Poses | Useful metadata | Licence |
|---|---|---|---|---|---|
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) | Yes, 460–1000+ scenes | Static | COLMAP aligned to laser scan, metric | Scene types | NC |
| [RealEstate10K](https://google.github.io/realestate10k/) | Mostly, ~80K clips | Static | SLAM + BA | None | Poses CC BY 4.0; video rights separate |
| [DL3DV-10K](https://github.com/DL3DV-10K/Dataset) | Indoor/outdoor labelled | Mostly static | COLMAP | 65 place types; reflection, transparency and lighting levels | CC BY-NC 4.0 |
| [Matterport3D](https://niessner.github.io/Matterport/) | Yes, 90 buildings | Static | Global alignment, mesh | **Room label per region** | Signed terms of use |
| [Nymeria](https://www.projectaria.com/datasets/nymeria/) | Mostly; 47 houses, 201 rooms | Yes: first-person and observer views | XSens + Aria | Location and room | CC BY-NC 4.0 |
| [Aria Digital Twin](https://www.projectaria.com/datasets/adt/) | Yes, 2 sites | Yes, mocap | Mocap + digital twin | — | NC |
| [Ego-Exo4D](https://arxiv.org/abs/2311.18259) | Mixed, 123 scenes | Yes; moving head camera + 4–5 static GoPros | Aria SLAM; GoPros by PnP | 8 activity domains | Docs say research and commercial use (licence text not read) |
| [DyCheck iPhone](https://arxiv.org/abs/2210.13445) | Mixed, 14 sequences | Humans and pets | Record3D | — | Apache-2.0 |

Suggested reference:

- **Static, indoor:**
  - **ScanNet++.** Its DSLR test views are captured *off* the scanning path, so they are genuine
    extrapolation targets.
  - **DL3DV-10K, indoor subset.** Place-type labels give facets for free.
  - **RealEstate10K.** Volume and home interiors.
- **Facet labels:** Matterport3D's per-region room labels give real room-type facets without a VLM.
- **Dynamic sets** (Nymeria, Aria, Ego-Exo4D, DyCheck) are listed for completeness. With the
  scope limited to static scenes, they are not needed.
- **Licensing:** nearly everything is non-commercial. That is fine for internal measurement, but
  check before anything is trained into a product.

### 4.2 Metrics

- **Primary:** conditional denoising loss, as in §1.2, with co-visibility masks and timestep bands.
- **Visible and hidden regions:**
  - DyCheck's co-visibility-masked mPSNR, mSSIM and mLPIPS for visible regions;
  - GCD's metrics on occluded pixels for hidden ones;
  - splits by input–target overlap: NoPoSplat bins RealEstate10K at 0.05–0.3, 0.3–0.55 and
    0.55–0.8, measured with RoMa.
- **Camera adherence:** re-estimate poses of the generated frames with COLMAP or GLOMAP, and
  report rotation and translation error. Add TSED and [MEt3R](https://github.com/mohammadasim98/met3r)
  for multi-view consistency.
- **Distribution:** FID/FVD on far views, with DINOv2 features (Stein et al. 2023 found these track
  human judgements of diffusion samples better than Inception's).
- **A caution on far views:** PSNR penalises plausible hallucination in occluded areas ("Appreciate
  the View", 2025). Prefer loss or distribution metrics there.

### 4.3 Building reference episodes

An **episode** is one real input frame plus a camera path of target frames through the same
static scene, with a per-pixel visible/hidden mask for each target. A **reference item** is a
scene (one room), scored as the mean over its episodes.

1. **Scenes.**
   - **Sources:** ScanNet++ held-out scenes, DL3DV indoor benchmark scenes, and RealEstate10K test
     clips.
   - **Static only:** drop clips where the `person` annotator fires.
   - **One room per episode:** cut walkthroughs where a per-keyframe room label changes, so a facet
     label holds for the whole episode.
2. **Geometry.**
   - **Poses and intrinsics:** from the dataset; undistort ScanNet++'s fisheye DSLR images.
   - **Dense depth:** ScanNet++ renders it from the laser-scan mesh. DL3DV and RealEstate10K
     estimate it, with scale and shift fitted per frame to the dataset's SfM points.
3. **Input frames: 2–3 per scene, spread out.** A frame qualifies if:
   - `room_view.score` > 0.5;
   - its median depth is above about 1.5 m (not a close-up of a wall);
   - it is sharp;
   - it contains no people.
4. **Target path.** Which recipe applies depends on the STDM's conditioning (question 2 in §8.1).
   - **Image + camera path → video:** the real frames after the input, at a stride *s* (play the
     clip backwards to double the episodes).
     - Choose *s* so that per-frame camera motion stays inside the range of the synthetic training
       paths. Otherwise the loss measures trajectory mismatch, which is out of scope.
     - Within that, prefer paths that end with little overlap with the input.
   - **Image + arbitrary target cameras:** sample any frames to fill the overlap bins. ScanNet++'s
     off-path DSLR views make good far targets.
5. **Visibility masks.**
   - Back-project each target pixel with the target depth, and project it into the input camera.
   - The pixel is visible if it lands in the image and passes an occlusion test against the input
     depth (within about 5% of depth). Otherwise it is hidden.
   - A frame's overlap is its visible fraction. Where depth is unreliable, use RoMa match
     confidence instead.
   - Bin frames at 0.55–0.8, 0.3–0.55, 0.05–0.3 and under 0.05. The last bin is pure
     hallucination.
6. **Normalisation.**
   - Express poses relative to the input camera, and rescale so the input frame's median depth is 1.
   - Crop and resize to the proxy's resolution, adjusting the intrinsics, and record the field of
     view.
   - Apply exactly the same normalisation to the synthetic fine-tuning episodes.
7. **Loss.**
   - Encode the clip. The input frame is the condition; only the target latents are noised.
   - Use seeded noise and a fixed grid of about 8 noise levels, shared by every model.
   - Downsample the masks to the latent grid. Wan's VAE compresses 8× in space and 4× in time,
     with the first frame encoded alone.
   - Average the squared error over hidden and over visible cells, per overlap bin.
   - **Reliability:** split-half agreement across episodes and noise draws.
8. **Benchmark side.**
   - Export each episode's input frame *and* its lowest-overlap target frame as
     `image-manifest-v1` rows, so both margins become features.
   - **Hypothesis to test:** the far frame's margin predicts hidden-region loss better than the
     input frame's.
9. **Synthetic side and R′.** Build them with the identical recipe from Infinigen renders and from
   disjoint real scenes, so designs differ only in scene content.
10. **Leakage.**
    - Use test splits.
    - Compare zero-shot loss on RealEstate10K train scenes against test scenes. If train scenes
      score lower, the pretrained model has likely seen them, so lean on ScanNet++.

**Cost.** 1,000 scenes × 3 episodes × 8 noise levels is 24,000 forward passes per fine-tuned
model, so evaluation may cost as much as the fine-tune. Measure split-half reliability early, and
trim scenes, episodes or noise levels to what reliability needs.

## 5. Connecting the proxy to the coverage benchmark

### 5.1 Checks

Run the proxy designs and the benchmark on the same posed reference (§1.4).

- **Per item:** within each design, the Spearman correlation between the benchmark's margin and
  the proxy's gap, and the AUROC of the margin for gap > τ.
- **Per set:** the Kendall correlation across designs between benchmark coverage and mean proxy gap.
- **Ablation concordance:** `coverage-bench ablate` removes a category and reports which
  reference items lose coverage. Removing the same category from the proxy's training set should
  raise the gap on the same items. This is the comparison that cancels the domain gap.

### 5.2 Learning the benchmark's space from proxy labels

`coverage-iterate` showed that a per-direction test can't learn from a few dozen human pairs: the
nuisance is spread over hundreds of directions, and no direction passed in round 1 (81 answers).
The planned next step was a joint subspace test, or a metric learned from the pairs.

Proxy gaps make that metric learnable. One run gives a continuous label for every reference
item, and a design ablation gives pairs (item, nearest synthetic row) whose gap changed. Then:

- Fit a low-rank Mahalanobis metric, or a small head on DINOv2 features, that maximises
  agreement between the k-NN margin and the proxy gap.
- Hold out whole designs for testing.

**What the toy says about this (experiment 5, §6.6).** A linear metric learned from proxy gaps
helped only a little on held-out designs. Within-design ρ went from 0.50 to 0.53, and low-rank
metrics did worse than none. The limit was the representation: cell counts reached 0.63, because
a fixed appearance embedding doesn't separate the facet combinations the model fails on.

So a learned metric is cheap and worth trying, but the bigger levers are probably:

- a model-aware space (the proxy's own features, §2.2);
- facet counts as extra inputs to the per-item classifier (§2.3).

Human ratings remain a check on what people see. The proxy is the check on what the model uses.

### 5.3 Facet labels and facet counts

**What a facet count is.**
- A *facet* is one attribute axis with a few discrete values: room type, style, lighting,
  floor material (§2.6).
- A real clip's *facet count* in a synthetic set is how many synthetic units share its value on
  one facet, or on a combination of facets.
- **Example:** "kitchens: 3 scenes; dim light: 2 scenes; (kitchen, dim): 1 scene".
- **Features from it:** the count for each single facet, the rarest single facet, the rarest pair,
  and the exact cell. All are log-scaled, since effects are roughly log-linear in frequency
  (Udandarao et al. 2024).

So a count needs the same facet labels on both sides.

| Facet | Synthetic side (no vision model needed) | Real side |
|---|---|---|
| Room type | Infinigen's `coarse/solve_state.json` tags room objects with their semantics (`Semantics(bedroom)`, `Semantics(bathroom)`). `gen_traj.py` keeps each trajectory inside one room, so the room the subject is placed in labels the video | Dataset labels where they exist (Matterport3D regions, DL3DV place types, ScanNet++ scene types); otherwise a VLM on keyframes |
| Furniture and objects | The same file tags each object with its generator (`FromGenerator(BedFactory)`, `FromGenerator(DeskLampFactory)`) | A VLM or an open-vocabulary detector on keyframes |
| Lighting | Render settings (e.g. the `relit` manifest variant) | A VLM multiple-choice question: natural, artificial, dim |
| Style, materials, layout | Infinigen's generator choices (material and factory parameters), recorded at generation time if they aren't already | A VLM multiple-choice question per facet |

- **Real-side mechanics:** the benchmark already has the machinery. A `facets` annotator would add
  columns like `facet.room_type` and `facet.lighting` to `manifest.csv`, as `person` and
  `room_view` do. `config/categories.yaml` already maps each label source onto one shared room
  vocabulary, and the other facets need the same mapping.
- **What to count:** distinct *scenes*, or distinct rooms, not videos. `v4_100k` has 100,000
  videos of 8 scenes, so counting videos would call a kitchen "covered" by thousands of
  near-duplicates of one room.
- **Agreement check:** before trusting a cell-level comparison, run the real-side labeller on a
  sample of renders and compare with the generator's metadata, one confusion matrix per facet.
  Where they disagree, part of a measured gap is a labelling gap.

### 5.4 Which view pairs to score

Covering camera trajectories is out of scope, but the camera still matters in one place: choosing
*which* input and target views of each reference scene to score.

- **Near targets are mostly reprojection.** A target view that overlaps the input heavily tests
  geometry, not whether the scene was predictable.
- **Scene coverage shows up when the target looks somewhere the input can't see.**
- **So:**
  - Pick pairs that span the range the STDM is asked to look at inference (question 2 in §8.1).
  - Bin them by overlap, as NoPoSplat bins RealEstate10K at 0.05–0.3, 0.3–0.55 and 0.55–0.8.
  - Report the hidden-region loss per bin.

ScanNet++'s off-path DSLR views are natural far targets.

## 6. Toy experiments

Code and raw results: [src/research-code/](../../src/research-code/). The toys test *methods*
and show *mechanisms*. No effect size in them transfers to a real STDM.

### 6.1 Setup

**Scenes.** A scene is a ring of 8 wall slots, each holding one object. Three facets define it,
5 × 3 × 3 = 45 cells:

| Facet | Values | What it sets |
|---|---|---|
| Room type | 5 | A template sequence of objects, at a random rotation, with 15% of slots swapped for random objects |
| Style | 3 | A colour transform and a floor pattern (retro is checkered) |
| Lighting | 3 | A gain and a tint |

Restaurant + retro is the toy's 1950s diner. Restaurants share tables, chairs, windows and doors
with living rooms, and the counter with kitchens.

**Task.** A view shows three slots, as an 8 × 24 RGB image. Given one input view and an offset of
1–4 slots, the model predicts the view that far round:

- **Offset 1:** two of the three target slots are visible in the input, so it is mostly
  reprojection.
- **Offsets 3–4:** none of the target is visible, so it has to be hallucinated from what the model
  knows about rooms of that kind.

**Training and scoring.**
- Proxies are trained with MSE on 3,000 scenes, which gives 96K input–target pairs.
- The reference is 900 scenes, uniform over cells, with one input view each.
- The ground truth per reference item is gap = log(error after training on a design / error after
  training on the reference distribution), averaged over seeds and offsets.
- Item-level seed SD of the gap is 0.02–0.04.

### 6.2 Experiment 1: which cheap score tracks the proxy's gap?

The proxy is an MLP. Nine synthetic designs of 3,000 scenes each, three seeds each:

| Design | What is missing | Mean gap | Items with gap > 0.2 |
|---|---|---|---|
| full | nothing | 0.005 | 1% |
| no_diner | restaurant × retro (3 cells) | 0.018 | 6% |
| no_restaurant | 9 cells | 0.155 | 21% |
| no_retro | 15 cells | 0.857 | 35% |
| no_dim | 15 cells | 1.136 | 32% |
| pairs_only | every facet *pair* present, a third of the cells | 0.262 | 42% |
| random_half | a random half of the cells | 0.210 | 33% |
| living+restaurant | bedroom, bathroom, kitchen; and the diner | 0.587 | 56% |
| living+bathroom | bedroom, kitchen, restaurant | 0.523 | 54% |

How well each cheap score, signed so that high means less covered, tracks the gap:

| Score | Stands in for | Item ρ (pooled) | AUROC, gap > 0.2 | Item ρ (within design) | Set ρ (9 designs) |
|---|---|---|---|---|---|
| Appearance k-NN margin (pixel PCA) | DINOv2, unadapted | 0.58 | 0.88 | 0.50 | 0.87 |
| Content k-NN margin (bag of visible objects) | A caption space | 0.25 | 0.68 | 0.22 | 0.22 |
| Room-type count | A category tree | 0.49 | 0.78 | 0.31 | 0.07 |
| Rarest single facet | Independent facets | 0.63 | 0.87 | 0.48 | 0.68 |
| Rarest facet pair | Pairwise facet coverage | 0.69 | 0.91 | 0.57 | 0.68 |
| Exact cell count | Full combinations | **0.72** | **0.92** | **0.63** | 0.57 |
| Proxy-feature k-NN (one proxy trained on all synthetic data) | §2.2, model features | 0.59 | 0.88 | 0.50 | **0.98** |
| Gradient k-NN (LESS-style, 600-step warm-up) | §2.2, gradients | 0.64 | 0.88 | 0.59 | 0.63 |

What it shows:

- **Room-type counts are the weakest facet score**, and useless at set level (0.07): a category
  tree can't see a missing style or lighting.
- **The finest facet unit wins per item, because this proxy does not compose.**
  - With every facet pair present but only a third of the cells (pairs_only), the mean gap was
    still 0.26.
  - That property belongs to the MLP, not to the world: experiment 2 measures it for other models.
- **Appearance k-NN did reasonably** (AUROC 0.88), because this proxy's failures are appearance
  failures: unseen lighting and unseen style.
- **Content k-NN did badly.** A space's suitability depends on what the model fails at, which is
  the argument for the proxy as ground truth.
- **Proxy-feature coverage ranked the designs almost perfectly** (0.98). This one cheap score
  needed a single training run, and it is the strongest argument for putting a pretrained proxy's
  features into the benchmark as another reference space.
- **The diner question.** The diner's gap was:
  - 0.43 with living room + restaurant (no diner);
  - 0.79 with living room + bathroom;
  - 0.82 with no restaurants at all.

  Restaurant data does help the diner, as the user expected, but it leaves it far from covered:
  a gap of 0.43 is 1.5× the error. Even with every other cell present (no_diner), the diner's
  gap stayed at 0.48.

### 6.3 Experiment 2: do proxies agree with a bigger, pretrained target?

The "target" stands in for the STDM:

- **Architecture:** a patch transformer (width 256, 6 layers).
- **Pretraining:** 8,000 reference-like scenes covering every cell, with the camera offset hidden,
  as real video comes without camera labels.
- **Fine-tuning:** on each synthetic design.

Three proxies were trained on the same nine designs, two seeds each:

| Model | Architecture | Pretrained like the target | In-distribution error (full design) |
|---|---|---|---|
| target | Patch transformer, 256 × 6 | yes | 0.0036 |
| mlp | MLP | no | 0.0040 |
| patch | Patch transformer, 128 × 4 | no | 0.0044 |
| patch_pre | Patch transformer, 128 × 4 | yes, with shorter pretraining and fine-tuning | 0.0079 (underfit) |

Mean gap per design, relative to each model's own full-design error:

| Design | target | mlp | patch | patch_pre |
|---|---|---|---|---|
| no_diner | 0.05 | 0.01 | 0.03 | 0.00 |
| no_restaurant | 0.26 | 0.15 | 0.05 | 0.00 |
| no_retro | 0.87 | 0.85 | 0.81 | 0.59 |
| no_dim | 1.13 | 1.14 | 0.84 | 0.43 |
| pairs_only | 0.63 | 0.26 | 0.37 | 0.02 |
| random_half | 0.43 | 0.21 | 0.27 | 0.03 |
| living+restaurant | 0.84 | 0.58 | 0.48 | 0.11 |
| living+bathroom | 0.77 | 0.52 | 0.35 | 0.06 |
| **Agreement with target:** set-level ρ over 8 designs | — | 1.00 | 0.98 | 0.93 |
| item-level ρ within designs (mean) | — | 0.76 | 0.77 | 0.62 |
| gap size relative to target | 1 | 0.75 | 0.64 | 0.25 |

The diner's gap, by model:

| Training set | target | mlp | patch | patch_pre |
|---|---|---|---|---|
| Everything but the diner | 0.84 | 0.46 | 0.32 | 0.05 |
| Living room + restaurant, no diner | 0.81 | 0.41 | 0.26 | 0.04 |
| Living room + bathroom | 1.15 | 0.77 | 0.58 | 0.12 |
| No restaurants | 1.16 | 0.80 | 0.60 | 0.09 |

What it shows:

- **Design rankings transfer; gap sizes and per-item calls transfer much less.** Every proxy
  ordered the designs almost as the target did (ρ 0.93–1.00), which is encouraging for ranking
  synthetic sets. But:
  - gap sizes differed by up to 4×;
  - per-item agreement was 0.62–0.77.

  So a proxy can rank sets, but the threshold τ that turns a gap into "uncovered" has to be
  calibrated per model. That is the job of the STDM evaluations (§2.5).
- **Fit mattered more than shared pretraining.** The proxy pretrained like the target agreed
  *least*, because it was underfit: its full-design error was twice the others', and every gap
  shrank to a quarter of the target's. An under-trained proxy makes everything look covered.
- **Pretraining did not protect the target.** Its gaps were the largest of any model, and it
  composed least (pairs_only 0.63).
  - The toy's pretraining, with the offset hidden, may simply be too unlike the fine-tuning task
    to leave a prior that survives it.
  - Real video pretraining is far richer, so this says nothing about the size of the effect in an
    STDM.
  - It does say the effect should be measured, not assumed. The gain metric (§1.2), and the
    pretrained proxy's zero-shot loss, measure it.
- **The diner, in every model:** restaurant + living room left the diner better off than
  bathroom + living room (target: 0.81 against 1.15). That is the user's intuition. But in the
  three well-fit models the diner stayed far from covered even with *every other cell* present
  (target: 0.84). Restaurant data helps; it does not substitute.
- **Composition is a property of the model.** The pairs_only gap ranged from 0.02 (underfit) to
  0.63 (the best-fit model). The bigger, better-fit model needed the exact combinations most.
- **Cheap scores against the target's gaps.** Exact cell count tracked them best, item-level
  ρ 0.59, then the rarest facet pair at 0.54. k-NN in any model's features scored 0.44–0.49,
  including the target's own features. In this toy, facet counts beat every embedding per item;
  feature spaces were strongest only at set level (experiment 1).

### 6.4 Experiment 3: how many proxy runs a surrogate needs

**Setup.**
- **Groups:** the 15 (room type, style) groups, with lighting uniform within each.
- **Runs:** each MLP run trains on 2,000 scenes spread evenly over a random half of the groups.
  Its outcome is the mean log error of each reference group.
- **Training data:** 160 runs; 40 more are held out for testing.
- **Surrogates compared:**
  - a linear datamodel per reference group: 16 coefficients each, ridge;
  - a facet model shared by every reference group: one intercept per reference group, plus four
    shared terms (own group present, share of its room type present, share of its style present,
    share of all groups present);
  - leave-one-group-out ablations: 16 runs, effects added up.

**Score.** The correlation across held-out runs between predicted and actual outcome, averaged
over reference groups:

| Runs used | Linear datamodel | Facet model | Leave-one-out, added up |
|---|---|---|---|
| 8 | 0.44 | **0.73** | |
| 16 | 0.58 | **0.75** | 0.58 |
| 32 | 0.68 | 0.76 | |
| 64 | 0.73 | 0.76 | |
| 160 | 0.77 | 0.76 | |

- **Noise is not the limit.** Seed noise (SD 0.03 in log error) is tiny against the spread between
  subsets (SD 0.56), so a perfect predictor could reach r ≈ 1.0. The plateau near 0.77 is
  structure no additive model captures: interactions between which groups are present.
- **Facet structure buys runs.** Four shared terms predict held-out subsets from 8 runs about as
  well as a per-group datamodel does from 64.
- **One-at-a-time ablations predict half-subsets poorly.** Removing one group from the full set
  is a different regime from removing half of them.
- **The coefficients answer the composition question directly.** Fitted from 64 runs (SD across
  resamples in brackets):

  | Term | Change in log error |
  |---|---|
  | The item's own group present | −0.55 (0.02) |
  | All groups of its room type present, against none | −0.58 (0.02) |
  | All groups of its style present | −0.48 (0.17) |
  | All groups present (less data per group) | +0.28 (0.15) |

  So this proxy does transfer along both facets, room and style, partly. The room-type terms are
  well determined from as few as 8 runs; the style and total-share terms need more.

**For a real proxy.** Measure seed noise first. The toy's noise was negligible; a real proxy's
will not be, and from experiment 4 noise caps every correlation by the square root of
reliability. If two seeds of one design differ by much of what separates designs, average seeds
before fitting anything.

### 6.5 Experiment 4: how many STDM evaluations to trust a proxy

The question is how many STDM evaluations it takes to establish the correlation, across candidate
synthetic sets, between proxy score and STDM score. Gaussian simulation, 4,000 draws per cell:

| True ρ | Pairwise decisions right | 95% interval of Spearman, n = 8 | n = 12 | n = 20 | n for 80% power, ρ > 0 | ρ > 0.5 |
|---|---|---|---|---|---|---|
| 0.5 | 67% | −0.29 to 0.90 | −0.10 to 0.85 | 0.04 to 0.78 | 24 | — |
| 0.7 | 75% | −0.02 to 0.95 | 0.18 to 0.92 | 0.32 to 0.87 | 12 | 65 |
| 0.8 | 80% | 0.19 to 0.98 | 0.36 to 0.94 | 0.49 to 0.92 | 9 | 24 |
| 0.9 | 86% | 0.43 to 1.00 | 0.59 to 0.97 | 0.69 to 0.96 | 6 | 11 |

- **Noise attenuates the correlation.** Seed noise on either side lowers the measured
  correlation by the square root of each side's reliability. With reliability 0.5 on both sides,
  a true 0.8 measures as 0.4. Average seeds, or pick candidate sets far enough apart that design
  differences dominate seed noise.
- **What to ask for:** 8–12 STDM evaluations, spread across the range the proxy predicts, tell a
  useful proxy (ρ ≈ 0.8) from a useless one. They don't pin its accuracy down; that takes 20 or
  more.
- **A cross-check:** ρ = 0.8 corresponds to the ~80% pairwise accuracy DataDecide reports for
  small-scale LLM data decisions.

### 6.6 Experiment 5: learning the benchmark's metric from proxy gaps

**Setup.**
- **Labels:** experiment 1's per-item gaps.
- **Space:** the appearance embedding (pixel PCA, 32 dimensions).
- **Fit:** a linear map W, chosen so that the benchmark's k-NN margin in W-space correlates with
  the gap. Adam on the Pearson correlation, with a soft minimum over synthetic rows.
- **Test:** leave one design out; the score is on the held-out design.

| Metric | Within-design ρ (mean over 8 held-out designs) | AUROC, gap > 0.2 |
|---|---|---|
| Identity (the unlearned margin) | 0.50 | 0.85 |
| Learned, rank 4 | 0.39 | 0.77 |
| Learned, rank 8 | 0.49 | 0.84 |
| Learned, full rank (32) | 0.53 | 0.86 |

A small, consistent gain at full rank, and losses at low rank. For comparison, the exact cell
count scored ρ = 0.63 on the same items.

The appearance space places a diner photo near retro living rooms and modern restaurants. No
linear reweighting of it says "this combination is missing". A real 768-dimensional DINOv2 space
carries more information than a 32-dimensional pixel PCA, so the gain there could be larger. But
the toy's lesson is that the representation, more than the metric, sets the ceiling.

### 6.7 What the toys do not show

- **Effect sizes.** Real STDMs, real domain gaps and real facets all differ. The toy has no
  render-vs-photo gap, and its synthetic and reference sets come from one generator.
- **Diffusion.** The proxies regress the posterior mean with MSE; they don't sample. Denoising
  loss is the same kind of quantity, but timestep structure is absent.
- **A real target.** The "target" in experiment 2 is a larger toy model, not an STDM. What the
  toys show is how the proxy can go wrong:
  - architecture and fit changed gap sizes and per-item calls far more than design rankings;
  - an under-trained proxy hid gaps;
  - pretraining did not, by itself, make the toy target robust.

  So choose the proxy to match the STDM, train it to convergence, and check it against the STDM
  where possible.

## 7. Risks and open questions

- **The proxy is not the STDM.**
  - *Risk:* architecture, pretraining, scale and fine-tuning regime change gap sizes and per-item
    calls. In the toy they changed set rankings much less (§6.3).
  - *Mitigation:* match what is known about the STDM, use two proxies with different biases, and
    calibrate with STDM evaluations when possible.
- **Rankings depend on compute.**
  - *Risk:* the best data filter flips between 32M and 640M samples seen (Goyal et al. 2024), and
    whether to keep easy or hard examples depends on data size (Sorscher et al. 2022).
  - *Mitigation:* run a subset of designs at two budgets, and treat any decision that flips as
    undecided.
- **Seed noise vs effect size.**
  - *Risk:* real effects may be small next to run-to-run noise.
  - *Mitigation:* measure seed variance first (two seeds on a few designs), and use common random
    numbers for the evaluation noise and timesteps. In the toy, item-level seed SD was 0.02–0.04
    in log error, against design effects of 0.02–1.1.
- **Real test coverage of the facets.**
  - *Risk:* each facet cell needs enough real items to estimate its error, and cell counts grow
    exponentially with axes.
  - *Mitigation:* use few, coarse axes. Real-side labels come from a VLM, checked against
    generator metadata (§5.3).
- **Loss is not perceptual quality.**
  - *Risk:* likelihood favours simple images.
  - *Mitigation:* the ratio to a real-trained proxy removes item complexity, and sample-based
    checks on a subset confirm the loss tracks quality.
- **The domain gap swamps content effects.**
  - *Risk:* absolute gaps on real clips are dominated by render vs photo appearance.
  - *Mitigation:* compare designs from the same generator (§1.5).
- **Fine-tuning erodes the prior.**
  - *Risk:* if renders pull a pretrained proxy away from real video, the gap can grow with more
    synthetic data.
  - *Mitigation:* the gain metric (§1.2) shows it per item. That is a finding, not a failure of
    the method.
- **Optimising the generator against the proxy.**
  - *Risk:* a proxy can rank systematically wrong until a simulator exploit is found
    (Kadian et al. 2020).
  - *Mitigation:* keep a held-out real evaluation the generator is never tuned on.
- **Licences.**
  - *Risk:* most indoor multi-view datasets, and several candidate proxies, are non-commercial.
  - *Mitigation:* fine for measurement; check before anything trained on them ships.
- **Scene vs dynamics:** the scope assumes scene coverage and dynamic content (humans, motion)
  affect the STDM roughly independently. If a scene type only fails *with* people in it (a
  crowded diner), a static-scene measurement won't see it. Spot-check later with a few dynamic
  clips.

## 8. Plan

### 8.1 Questions for the team

Each answer changes the design:

1. **Initialisation:** is the STDM fine-tuned from a pretrained video model? Which one, and which
   parameters are trained (full, LoRA, adapters)? This decides the proxy (§3).
2. **Conditioning at inference:** one image, a video, or several views? What camera
   parameterisation, and how far from the input view is it asked to look? This decides
   ReCamMaster vs Wan-Fun-camera, and which view pairs to score (§5.4).
3. **Training data:** synthetic only, or mixed with real? Which manifest? `v4_100k` has 8
   distinct scenes. If real data is in the mix, the proxy's fine-tuning set must be mixed the same
   way.
4. **Current evaluation:** what does the team measure now? Per-clip numbers on any real data
   would give free item-level checks.
5. **Access:** are there existing STDM checkpoints trained on different data versions (`v4`,
   `dna`, `relit`)? Each one, scored on the posed reference, is a free set-level calibration point
   for §2.5. Beyond that, ask for 8–12 evaluations of designed sets (experiment 4).

### 8.2 Phases

| Phase | Work | Runs | Decision at the end |
|---|---|---|---|
| 0. Reference | Build a posed, static indoor reference: ~1,000 scenes from ScanNet++, the DL3DV indoor subset and RealEstate10K, built as episodes (§4.3). Export input and far frames as an `image-manifest-v1` reference so the benchmark runs on the same items | 0 | — |
| 1. No training | Score the reference with the pretrained proxy: zero-shot loss (what the prior covers), with split-half reliability over noise draws. Compute k-NN coverage in the proxy's features next to DINOv2/CLIP/SigLIP | 0 fine-tunes | Is per-item loss reliable enough? If not, add noise draws or targets per clip |
| 2. Designed ablations | LoRA fine-tunes on static renders of the Infinigen scenes (or composition videos with the trajectory and human mix held fixed). Designs: number of distinct scenes (1, 2, 4, 8, and more if further rooms can be generated); each room type left out; one or two other scene facets (style, materials) left out or held to one value; a held-out facet combination; the full set; a matched real set R′. Two seeds; the full set and two ablations also at a second budget. Second, prior-neutral proxy (§3.4) on the same designs, plus a randomised-scenes-only control | 20–40 | Do benchmark margins track proxy gaps (AUROC > 0.8 within designs, §5.1)? Yes: keep the benchmark as the cheap front end and set its threshold from the proxy. No: learn its metric from proxy labels (§5.2), or move it to proxy features |
| 3. Surrogates | Facet-mixture regression and per-item classifier (§2.3), with the next runs chosen where the surrogate is least sure | 30–100 | Held-out-design calibration good enough to stand in for proxy runs? |
| 4. STDM link | 8–12 STDM evaluations spread across the surrogate's predicted range; co-kriging | 8–12 STDM | Proxy–STDM correlation and its interval |

Measure the cost of one proxy fine-tune before committing. Phases 2 and 3 are stated in runs so
they scale with whatever that cost turns out to be.

### 8.3 What is cheap to start now

Phase 0 and phase 1 need no access to the STDM and no answers from the team. Building the posed
reference and running a pretrained Wan-1.3B camera model's loss over it would show within days
whether per-item proxy loss is reliable enough to serve as ground truth.

## References

**Coverage metrics**
- Naeem et al. 2020. Reliable Fidelity and Diversity Metrics for Generative Models. ICML. [arXiv:2002.09797](https://arxiv.org/abs/2002.09797)
- Kynkäänniemi et al. 2019. Improved Precision and Recall Metric for Assessing Generative Models. NeurIPS. [arXiv:1904.06991](https://arxiv.org/abs/1904.06991)

**Proxy → target transfer of data decisions**
- Gadre et al. 2023. DataComp. NeurIPS D&B. [arXiv:2304.14108](https://arxiv.org/abs/2304.14108): filter rankings largely consistent across scale, rank correlations 0.71–0.90.
- Magnusson et al. 2025. DataDecide. ICML. [arXiv:2504.11393](https://arxiv.org/abs/2504.11393): a single small scale gets ~80% of pairwise corpus comparisons right; continuous likelihood metrics are the most predictive.
- Goyal et al. 2024. Scaling Laws for Data Filtering: Data Curation cannot be Compute Agnostic. CVPR. [arXiv:2404.07177](https://arxiv.org/abs/2404.07177)
- Liu et al. 2025. RegMix. ICLR. [arXiv:2407.01492](https://arxiv.org/abs/2407.01492): 512 1M-parameter runs rank mixtures for 1B models at ρ = 0.97.
- Ye et al. 2025. Data Mixing Laws. ICLR. [arXiv:2403.16952](https://arxiv.org/abs/2403.16952)
- Khaddaj, Engstrom, Madry 2025. Small-to-Large Generalization. ICLR. [arXiv:2505.16260](https://arxiv.org/abs/2505.16260)
- Sorscher et al. 2022. Beyond neural scaling laws. NeurIPS. [arXiv:2206.14486](https://arxiv.org/abs/2206.14486)
- Engstrom, Feldmann, Madry 2024. DsDm. ICML. [arXiv:2401.12926](https://arxiv.org/abs/2401.12926): similarity-based selection often underperforms random.

**Datamodels and attribution**
- Ilyas et al. 2022. Datamodels. ICML. [arXiv:2202.00622](https://arxiv.org/abs/2202.00622)
- Park et al. 2023. TRAK. ICML. [arXiv:2303.14186](https://arxiv.org/abs/2303.14186)
- Pruthi et al. 2020. TracIn. NeurIPS. [arXiv:2002.08484](https://arxiv.org/abs/2002.08484)
- Xia et al. 2024. LESS. ICML. [arXiv:2402.04333](https://arxiv.org/abs/2402.04333)
- Malladi et al. 2023. A Kernel-Based View of Language Model Fine-Tuning. ICML. [arXiv:2210.05643](https://arxiv.org/abs/2210.05643)
- Georgiev et al. 2023. The Journey, Not the Destination: How Data Guides Diffusion Models. [arXiv:2312.06205](https://arxiv.org/abs/2312.06205)
- Zheng et al. 2024. Intriguing Properties of Data Attribution on Diffusion Models (D-TRAK). ICLR. [arXiv:2311.00500](https://arxiv.org/abs/2311.00500)
- Mlodozeniec et al. 2025. Influence Functions for Scalable Data Attribution in Diffusion Models. ICLR. [arXiv:2410.13850](https://arxiv.org/abs/2410.13850)
- Xie et al. 2024. Data Attribution for Diffusion Models: Timestep-induced Bias. TMLR. [arXiv:2401.09031](https://arxiv.org/abs/2401.09031)
- Jia et al. 2019. Efficient Task-Specific Data Valuation for Nearest Neighbor Algorithms. PVLDB. [arXiv:1908.08619](https://arxiv.org/abs/1908.08619)
- Just et al. 2023. LAVA. ICLR. [arXiv:2305.00054](https://arxiv.org/abs/2305.00054)

**Simulators and synthetic data**
- Ruiz, Schulter, Chandraker 2019. Learning to Simulate. ICLR. [arXiv:1810.02513](https://arxiv.org/abs/1810.02513)
- Kar et al. 2019. Meta-Sim. ICCV. [arXiv:1904.11621](https://arxiv.org/abs/1904.11621)
- Sun et al. 2021. AutoFlow. CVPR. [arXiv:2104.14544](https://arxiv.org/abs/2104.14544)
- Mishra et al. 2022. Task2Sim. CVPR. [arXiv:2112.00054](https://arxiv.org/abs/2112.00054)
- Mayer et al. 2018. What Makes Good Synthetic Training Data for Learning Disparity and Optical Flow Estimation? IJCV. [arXiv:1801.06397](https://arxiv.org/abs/1801.06397)
- Kadian et al. 2020. Sim2Real Predictivity. RA-L. [arXiv:1912.06321](https://arxiv.org/abs/1912.06321)
- Jiang et al. 2025. MegaSynth. CVPR. [arXiv:2412.14166](https://arxiv.org/abs/2412.14166): synthetic-only 21.50 vs 23.89 dB real on DL3DV; 100K → 700K scenes adds ~0.35 dB.
- Xie et al. 2024. LRM-Zero. NeurIPS. [arXiv:2406.09371](https://arxiv.org/abs/2406.09371): the gap to Objaverse training grows as views get sparser (GSO 8 views 30.78 vs 31.90 dB; ABO 4 views 25.41 vs 28.92).
- Bai et al. 2025. ReCamMaster. ICCV. [arXiv:2503.11647](https://arxiv.org/abs/2503.11647)
- He et al. 2024. CameraCtrl. [arXiv:2404.02101](https://arxiv.org/abs/2404.02101): camera data with diverse trajectories and appearance close to the base model's works best.
- Van Hoorick et al. 2024. Generative Camera Dolly. ECCV. [arXiv:2405.14868](https://arxiv.org/abs/2405.14868)

**Concept frequency and composition**
- Udandarao et al. 2024. No "Zero-Shot" Without Exponential Data. NeurIPS. [arXiv:2404.04125](https://arxiv.org/abs/2404.04125)
- Parashar et al. 2024. The Neglected Tails in Vision-Language Models. CVPR. [arXiv:2401.12425](https://arxiv.org/abs/2401.12425)
- Wiedemer et al. 2025. Pretraining Frequency Predicts Compositional Generalization of CLIP. [arXiv:2502.18326](https://arxiv.org/abs/2502.18326)
- Okawa et al. 2023. Compositional Abilities Emerge Multiplicatively. NeurIPS. [arXiv:2310.09336](https://arxiv.org/abs/2310.09336)
- Park et al. 2024. Emergence of Hidden Capabilities. NeurIPS. [arXiv:2406.19370](https://arxiv.org/abs/2406.19370)
- Uselis, Dittadi, Oh 2025. Does Data Scaling Lead to Visual Compositional Generalization? ICML. [arXiv:2507.07102](https://arxiv.org/abs/2507.07102)
- Lippl & Stachenfeld 2025. When does compositional structure yield compositional generalization? ICLR. [arXiv:2405.16391](https://arxiv.org/abs/2405.16391)
- Liang et al. 2024. How Diffusion Models Learn to Factorize and Compose. NeurIPS. [arXiv:2408.13256](https://arxiv.org/abs/2408.13256)
- Kamb & Ganguli 2025. An Analytic Theory of Creativity in Convolutional Diffusion Models. ICML. [arXiv:2412.20292](https://arxiv.org/abs/2412.20292)

**Predicting performance; likelihood as a signal**
- Deng & Zheng 2021. Are Labels Always Necessary for Classifier Accuracy Evaluation? CVPR. [arXiv:2007.02915](https://arxiv.org/abs/2007.02915)
- Miller et al. 2021. Accuracy on the Line. ICML. [arXiv:2107.04649](https://arxiv.org/abs/2107.04649)
- Kynkäänniemi et al. 2023. The Role of ImageNet Classes in Fréchet Inception Distance. ICLR. [arXiv:2203.06026](https://arxiv.org/abs/2203.06026)
- Stein et al. 2023. Exposing flaws of generative model evaluation metrics. NeurIPS. [arXiv:2306.04675](https://arxiv.org/abs/2306.04675)
- Nalisnick et al. 2019. Do Deep Generative Models Know What They Don't Know? ICLR. [arXiv:1810.09136](https://arxiv.org/abs/1810.09136)
- Goodier & Campbell 2023. Likelihood-based OOD Detection with DDPMs. BMVC. [arXiv:2310.17432](https://arxiv.org/abs/2310.17432)
- Kadkhodaie et al. 2024. Generalization in diffusion models arises from geometry-adaptive harmonic representations. ICLR. [arXiv:2310.02557](https://arxiv.org/abs/2310.02557)

**Multi-fidelity**
- Kennedy & O'Hagan 2000. Predicting the output from a complex computer code when fast approximations are available. Biometrika 87(1). [doi:10.1093/biomet/87.1.1](https://doi.org/10.1093/biomet/87.1.1)
- Klein et al. 2017. FABOLAS. AISTATS. [arXiv:1605.07079](https://arxiv.org/abs/1605.07079)
- Yen et al. 2025. Data Mixture Optimization: A Multi-fidelity Multi-scale Bayesian Framework. [arXiv:2503.21023](https://arxiv.org/abs/2503.21023)

**NVS evaluation**
- Gao et al. 2022. Monocular Dynamic View Synthesis: A Reality Check (DyCheck). NeurIPS. [arXiv:2210.13445](https://arxiv.org/abs/2210.13445)
- Ye et al. 2024. No Pose, No Problem (NoPoSplat). [arXiv:2410.24207](https://arxiv.org/abs/2410.24207)
- Asim et al. 2025. MEt3R. CVPR. [github.com/mohammadasim98/met3r](https://github.com/mohammadasim98/met3r)
- Appreciate the View (2025). [arXiv:2511.12675](https://arxiv.org/abs/2511.12675)
