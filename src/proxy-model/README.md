# Proxy model: the reference (phase 0), zero-shot scoring (phase 1) and fine-tunes (phase 2)

This is phase 0 of [docs/research/proxy-ground-truth.md](../../docs/research/proxy-ground-truth.md) §8.2: a posed,
static reference of real scenes, built as episodes that mirror what the STDM does. It is a
proof of concept: the reference and proxy use matching data for now, and are assumed good enough
for downstream. They can be redone once more is known about the STDM. All scene types count,
outdoor included. Nothing in the `coverage_benchmark` package imports this code.

## What an episode is

The STDM's static stage takes **one image** and generates views on an **orbit around a point it
picks in the scene**. A reference episode is therefore:

- **an input view:** one real photo;
- **a subject point:** the surface point hit by the input's centre ray, a neutral stand-in for
  the point the model picks;
- **targets:** real photos of the same scene that look at the subject point from other azimuths,
  ordered into an arc. Each comes with:
  - its pose relative to the input;
  - its azimuth;
  - its overlap with the input;
  - a visible/hidden mask (depth reprojection, docs §4.3).

Where a source has no orbit-like coverage, a second kind stands in: the camera stays put and
rotates.

| Source | Where from | Orbit episodes | Rotation episodes | Depth for masks |
|---|---|---|---|---|
| ScanNet++ (indoor) | S3, `pull.sh` | DSLR photos (~900 per scene, walked round the room, plus off-path test views) | Perspective crops of the 360° panoramas at 30° steps | Laser-scan mesh; panorama depth |
| DL3DV-10K (all scene types) | Already on the cluster | 960×540 frames of the walk-through videos | — | The scene's trained Gaussian splat (median depth), checked per scene |

## DL3DV from the cluster (`dl3dv_local.py`)

| Input | Path |
|---|---|
| Frames | `/mnt/data/scene4d/training_datasets_feedforward_video/DL3DV-10K_clean/<batch>/<hash>/video_4.mp4` (frame i is camera i) |
| Poses | `/mnt/data/scene4d/DL3DV-GS/<batch>/<hash>/cameras.json`: the same COLMAP poses as the video set's `transforms.json` (checked) |
| Depth | That scene's splat, `point_cloud/iteration_30000`, rendered as median depth: the first depth where accumulated opacity reaches 0.5, so faint floaters don't win |

`uv run --with av python src/proxy-model/dl3dv_local.py <batch>/<hash>` writes a check sheet. It
warps one frame into another using the depth and poses, and compares.

**The depth is fine on some scenes and poor on others.** At a 15° turn, 10 random scenes gave:

- **Good:** reprojection error 7–16 out of 255, mostly outdoor scenes and homes.
- **Poor:** 19–64, typically reflective floors and blank walls.

So episode building runs this check per scene, and takes the first `quota` scenes per group that
pass, from the ranked candidates in `selection/dl3dv_candidates.csv`. The local copy has about
8,000 scenes, so failures cost nothing. Fallbacks, if too many fail:

- the mesh depth in `s3://data-public/DL3DV-10K-Meshed`: ~640 MB tar per scene, ~37% kept;
- a monocular depth model aligned to the COLMAP points.

## Steps

1. **Select:** `select_scenes.py` (done) writes `selection/`. `selection/selection.png` charts it.
   - **ScanNet++:** 124 scenes, seeded and stratified by room type, weighted towards homes.
   - **DL3DV:** ranked candidates per top category, local scenes only, targeting 156 scenes.
2. **Pull ScanNet++** (done): `pull.sh meta`, `pull.sh pilot`, `pull.sh full`, each with `--run`.
   All 124 scenes are at `/mnt/data/nathan.reilly/datasets/scannetpp` (55 GB). Six have no mesh
   or panoramas on S3 and are skipped.
3. **Build episodes:** `uv run --with av python src/proxy-model/build_episodes.py --pilot`, or
   `--all` for every scene. Output goes to `/mnt/data/nathan.reilly/proxy-model/reference_poc/`:
   - `episodes/<source>/<scene>/<orbitN|panoK>/`: `input.jpg`, `targets/`, `masks/` (255
     visible, 0 hidden, 128 no depth), and `meta.json` (cameras, subject, azimuths, overlaps);
   - `episodes.jsonl` and `scenes.jsonl`, with the depth check per scene.
4. **Showcase:** `uv run python src/proxy-model/showcase.py` writes `.../reference_poc/showcase/index.html`.
   View it with `cd .../reference_poc/showcase && python3 -m http.server 8766 --bind 127.0.0.1`,
   then forward port 8766 in VS Code.

The modules behind these steps:

- `geometry.py`: the triangle rasteriser (mesh depth), visibility masks and orbit selection.
- `scannetpp.py`:
  - fisheye undistortion to a 960×640 pinhole at 90° horizontal field of view;
  - the pose fix: nerfstudio's world has x and y swapped and z negated relative to the mesh;
  - panoramas: elevation is measured from the scanner's +z, and panorama k uses scanner pose k
    (checked to ~1 cm).
- `dl3dv_local.py`: DL3DV frames, poses and splat median depth.

## Pilot results (2026-11-07)

18 episodes from 3 ScanNet++ and 3 DL3DV scenes, built in 2 minutes.

- **ScanNet++, per scene:** 2 orbits and 2 rotations.
  - Orbits have 4–6 targets and span 60–320°: handheld DSLR photos rarely keep one point
    centred.
  - Rotations always have 11 targets over 330°.
  - Depth check error: 5–8/255.
- **DL3DV, per scene:** 2 orbits with 5–12 targets. The hotel scene is a genuine 360° orbit
  capture.
  - 1 of 4 candidates failed the depth check (error 25.9/255) and was replaced.
## Full build (2026-11-07)

`build_episodes.py --all` (resumed once after a crash) built **770 episodes** with 5,862 target
views, from 274 scenes. They take 797 MB at `/mnt/data/nathan.reilly/proxy-model/reference_poc/episodes`.

| Source | Scenes | Episodes | Orbit span, median | Orbit targets, median | Orbits reaching 180° or more |
|---|---|---|---|---|---|
| ScanNet++ | 118 (6 skipped: no mesh) | 228 orbits + 235 rotations | 138° | 4 | 76 |
| DL3DV-10K | 156 of 212 tried | 307 orbits | 135° | 6 | 114 |

- **DL3DV depth check:** 56 of 212 DL3DV scenes failed. Pass rates range from 53% (parks) to
  100% (sports, religious buildings).
- **Person screen:** 44 inputs and 123 targets dropped.
- **Crash:** some scenes list off-path test photos the release withholds. They are skipped now.

## Phase 1: the pretrained proxy on the reference (zero-shot)

**Proxy:** Wan2.1-Fun-V1.1-1.3B-Control-Camera (Apache-2.0), through VideoX-Fun.

| Item | Location |
|---|---|
| Code | `/mnt/data/nathan.reilly/proxy-model/vendor/VideoX-Fun` @ e8c314f (running it needed your approval) |
| Weights | `/mnt/data/nathan.reilly/proxy-model/models` (HF revision ec24a603) |
| Environment | `src/proxy-model/.venv` (git-ignored), with torch 2.14.1+cu130 |
| Prompt | one fixed text prompt, its T5 embedding cached |

**What the model takes:** a single input image (its latent, plus CLIP features), the camera of
every frame relative to the first (Plücker ray maps), and the prompt. It denoises the whole clip at
once.

**What didn't work:** sparse orbit targets reached by one-frame jumps (`preview_samples.py`). The
proxy repeats the input view or smears, and the loss can't tell hidden regions from visible ones.
It only follows smooth paths at walkthrough speed, about 1.5° per frame.

**What is scored instead:** real clips, built by `build_clips.py` into
`/mnt/data/nathan.reilly/proxy-model/clips_poc`. Each is an input frame plus 32 real frames
(9 latent frames):

- ScanNet++: 48° panorama sweeps each way from each rotation input.
- DL3DV: up to 2 slow windows per scene (at most 2.5° per frame), forward and backward.
  - Masks tolerate noisy splat depth: 15% depth agreement, and anything beyond 4× the median depth
    counts as visible when it is in view.
  - Fast captures yield no clips.

**Scoring:** `score_clips.py`, with 6 noise levels (σ 0.15–0.9) × 2 draws, the noise seeded per clip.

- **Per latent frame:** the loss on hidden cells and on visible cells, with the camera's turn by
  that frame.
- **Pilot:** hidden loss is above visible loss in every clip, and both rise with the turn.
- **Split-half reliability with 4 draws:** 0.95–1.0 within a source, so 2 draws suffice.

**Report:** `phase1_report.py [--samples]` writes `/mnt/data/nathan.reilly/proxy-model/phase1/report/`:

- reliability: overall and within each source;
- loss against turn, and by noise level;
- zero-shot "excess" difficulty of unseen content per scene group (log hidden / visible);
- generated videos along real clips.

## Phase 2: fine-tuning the proxy (pilot done, 2026-11-09)

The proxy is fine-tuned on one dataset (a "design"), then scored again on phase 1's 792 reference clips, with the same noise.
The change from the zero-shot score is what the design taught it.

| Design | Training data | Scenes (train + val) | Clips |
|---|---|---|---|
| `dreamssl` | the dream-ssl corpus (the scenes the benchmark scores), rendered as camera paths | 126 + 9 | 24 per scene |
| `dl3dv` | real control: DL3DV scenes not in the reference, cut like the reference clips, person-screened | 126 + 9 | 2,342 + 60 |

**Steps:**

1. **Render the corpus** (`render_corpus.py`, which runs `blender_paths.py` inside Blender 5.2.2).
   - Each `.blend` gets two 360° rotations at 2° per frame and eye height, plus one slow walk at 3 cm per frame,
     turning at most 2.2° per frame.
   - Free space is checked by ray casts. The field of view is 60–90° per path.
   - Rendered in Cycles at 720×480 with the scene's own sun, sky, AgX and exposure. 480 frames per scene, about 14 h for
     all 135 on one GPU.
   - `render_corpus.sbatch` runs the same as a Slurm array: workers claim scenes atomically.
2. **Training clips** (`build_train_clips.py dreamssl|dl3dv`): 33-frame windows with the reference clips' limits
   (at most 2.5° per step, at least 8° in total). Translation is divided by frame 0's median depth. Each window's VAE
   latents and CLIP features are saved once.
3. **Fine-tune** (`train_lora.py`; `train_lora.sbatch` for pre-emptible Slurm).
   - A LoRA of rank 64 and alpha 32 on every linear layer of the 30 blocks. The camera adapter, VAE, CLIP and T5 stay frozen.
   - lr 1e-4, 2,000 steps × 4 clips.
   - Inputs and loss are identical to scoring, with Wan's shifted noise-level distribution.
   - The state is saved every 100 steps, and a restarted run resumes with the same samples and noise.
4. **Rescore** (`score_clips.py --lora ... --name ...`; `score_clips.sbatch` shards it over a pre-emptible array, and the
   parts merge).
5. **Report** (`phase2_report.py [--samples]`, written to `phase2/report/`). Each clip's change is reported for
   hidden, visible and excess, with intervals from resampling scenes and the reliability of the change across the two
   noise draws.
   - The covered-vs-not-covered contrast is fixed in `COVERED` before any corpus scores existed.
   - It is computed within each source and pooled. It is also computed on the corpus's change minus the control's,
     clip by clip.

**Slurm:** `rtx-intern-lowest` is pre-emptible with requeue and has no job cap. Scoring shards and fine-tunes both
resume, so they run there. Long single runs can stay in the one `rtx-intern` job.

### Pilot results (2026-11-09)

Change in loss on the 792 reference clips at step 2,000, against zero-shot. Brackets are 95% intervals from resampling
scenes.

| Fine-tune | ScanNet++ hidden | ScanNet++ visible | DL3DV hidden | DL3DV visible |
|---|---|---|---|---|
| Real control (DL3DV) | −0.7% [−0.7, −0.6] | +1.3% [+1.1, +1.4] | −2.8% [−3.0, −2.7] | −4.1% [−4.3, −3.9] |
| dream-ssl corpus | −2.0% [−2.1, −1.8] | −3.9% [−4.0, −3.7] | −0.3% [−0.4, −0.3] | −0.1% [−0.2, +0.0] |

- **The measurement responds.** Both fine-tunes move the reference loss well outside the intervals, and each lowers its
  own held-out loss (control 1–10%, corpus 5–13%, more at high noise).
- **Camera motion is confounded with the design.** Each fine-tune helps the reference source whose motion it trained on.
  - The control has no in-place rotations, and ScanNet++ reference clips are all in-place rotations.
  - The corpus clips are 70% in-place rotations.
  - The corpus's ScanNet++ gain is nearly the same for every room type (−1.5% to −2.7%), which fits motion or format
    more than content. Indoor content isn't ruled out.
- **The room-type prediction was not supported.** Covered minus not-covered on hidden regions, in log loss × 100:
  - ScanNet++: +0.2 [−0.0, +0.6];
  - DL3DV: −0.2 [−0.5, +0.0];
  - pooled: +0.1 [−0.1, +0.4];
  - pooled after subtracting the control: +0.2 [+0.0, +0.4], the wrong sign.
- **A per-clip change is less reliable than a raw score:** 0.68–0.86 within a source with two noise draws, against
  0.995 for raw scores.
- **The corpus's reference gain had levelled off by step 1,000.**

Designs should share a camera-motion mix before their content is compared. Leave-room-type-out runs of the corpus do
that by construction.

### Follow-up runs (started 2026-11-17)

Four more corpus fine-tunes, each compared with the pilot's full-corpus run:

| Run | Trains on | Tests |
|---|---|---|
| `dreamssl_rot` | turn-in-place clips only (2,129) | whether the ScanNet++ gain is camera motion |
| `dreamssl_walk` | walking clips only (895) | the other half of that test |
| `dreamssl_no_bed_living` | the corpus without bedrooms and living rooms (2,352) | whether real bedroom and living-room clips lose gain |
| `dreamssl_seed1` | the full corpus, seed 1 | how much two runs of one design differ |

- **Where they run:** one `process-host` job in the non-pre-emptible group, with 4 GPUs and one run per GPU.
  - Settings are in `process-host.toml`; its state is in `/mnt/data/nathan.reilly/proxy-model/process-host`.
  - A run is `run_finetune.sh GPU_SLOT RUN DESIGN [options]`: it trains, then submits its scoring as a pre-emptible array.
  - The trainer saves its state on SIGTERM and resumes when the host restarts it.
- **Report:** `phase2_followup_report.py` writes `phase2/report/followup.html`. Its leave-out test was fixed in code
  before any of these runs was scored.

## No people

Every input and target goes through the benchmark's person detector:

- **Detector:** `coverage_benchmark.prepare.annotators.person` (RT-DETR) on the images in memory.
  It reproduces the annotator's scores exactly on Places365 photos.
- **Rule:** a frame with max person score >= 0.5 is screened out, the same threshold the Places365
  reference used.
  - An input with a person: that candidate is skipped and the next-best is used.
  - A target with a person: that view is dropped. An orbit left with fewer than 3 targets is dropped.
  - Rotation episodes: crops with a person are dropped, and the input is the deepest person-free crop.
- **Record:** counts per scene are in `scenes.jsonl` (`person_screen`).

## RealEstate10K (left out of the proof of concept, 2026-11-07)

The official release at `/mnt/data/datasets/RealEstate10K` has **camera files only**: a YouTube
URL, then per-frame timestamps, intrinsics and poses. The frames must be downloaded from YouTube.

`re10k_fetch.py select` (done) chose 200 test clips into `selection/re10k_clips.csv`: one per video,
at least 60 frames, ranked by how far the camera turns (median 91°).
`re10k_fetch.py commands` prints the fetch commands without running them:

- yt-dlp of each clip's time range only, at most 720p, using imageio-ffmpeg's ffmpeg;
- frame extraction at the camera timestamps.

Some videos will have been taken down. RealEstate10K also has no depth, so its visibility masks
need either a monocular depth model scaled per clip by photometric consistency, or no
visible/hidden split for that source.

## Sizes

| | Scenes | Pilot | Full |
|---|---|---|---|
| ScanNet++ (subset of each scene, S3) | 124 (6 without panoramas) | 3 scenes, 2.8 GB | 58.6 GB |
| DL3DV-10K (cluster) | 156 after the depth check, from 3,525 local candidates | 3 scenes | 0 to pull |

## Notes

- **ScanNet++ has no usable copy on the cluster.** `users/yuxuan.xue/scannetpp_stage` is the S3
  upload's staging area, with `data/` emptied. `users/kelvin.cai/scannet*` aren't readable.
- **DL3DV-10K-Meshed on S3** stays available as the depth fallback.
- **DL3DV's labels** cover batches 1K–4K only, and are rough: one "Residential-area" scene is a
  building lobby.
- **Video decoding** uses PyAV through `uv run --with av`, so the project's dependencies are
  unchanged.
- **People** are not flagged in either source's metadata. The `person` annotator filters them at
  episode building.
