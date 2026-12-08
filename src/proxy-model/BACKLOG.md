# Proxy model backlog

Proxy-model work that is agreed but not started. Each entry says what it is, why, and what done
looks like. The benchmark's own backlog is [docs/BACKLOG.md](../../docs/BACKLOG.md).

## Open

- **Zero-shot scoring with plain MiniMax H3** (backlogged 2026-11-08; Wan comes first).
  - **What:** score the phase 1 reference clips with the released H3 FL2VA checkpoint, and compare
    the per-clip zero-shot difficulty with Wan's.
  - **Why:** the STDM is built on H3. If H3 and Wan rank clips alike within each source, Wan's
    scene-type baseline also describes the STDM's starting point. If they don't, the disagreement
    shows which scene types the two priors see differently.
  - **How:**
    - Weights: `/mnt/data/models/minimax-h3/original/FL2VA`, which is readable. The transformer
      is 62 GB and fits on one 96 GB GPU for short clips.
    - Clip length: H3 needs 17n+5 frames, so rebuild the clips at 39 frames.
    - Conditioning: H3 takes no camera input. Condition on the first frame only, and score low and
      mid noise levels, where the noisy clip itself shows the camera path. Run a pilot on about 50
      clips first, checking that the hidden/visible split behaves as it does for Wan.
    - Loss target: the released checkpoint is CFG-distilled, so its loss against the plain
      flow-matching target isn't comparable with a guidance-adjusted loss. Pick one target and
      record it.
    - Code: this needs an H3 inference codebase, which is external code that needs approval
      before it runs.
  - **Done when:** the 792 clips are scored, and the rank correlation with Wan's excess within each
    source is reported, with a visual comparison.

- **Pre-emptible helper GPUs for a fine-tune** (backlogged 2026-11-16).
  - **What:** let pre-emptible jobs take some of a fine-tune's clips each step. A fine-tune keeps one
    guaranteed GPU, and up to three helpers each compute one of the step's 4 clips when they are alive.
    The proposed layout is 3 pre-emptible 4-GPU jobs beside the 4-GPU main job, 16 GPUs in all.
  - **Why:** a single run finishes sooner. It doesn't raise the number of runs per GPU-hour.
  - **How:**
    - `process-host` can run the helper jobs, one host per job, each with its own settings and state
      folder, the pre-emptible QoS and Slurm's requeue. It keeps the helper processes alive.
    - The trainer needs new code to share a step's clips: hand them to live helpers, and compute a
      clip locally when its helper disappears.
    - A clip's noise depends only on its position in the run, so its gradient doesn't depend on which
      GPU computes it.
  - **Expected gain (estimated, not measured):** about 2× rather than 4×. Each helper receives the LoRA
    weights and returns a gradient every step, about 200 MB each, over a 10 Gb/s link; computing a clip
    takes about 1.4 s.
  - **Alternative for the same GPUs:** more single-GPU runs at once (more seeds, more leave-outs), which
    need no new training code.
  - **Done when:** a helped run reproduces a single-GPU run's weights within float noise, survives
    helpers being killed mid-step, and its measured speed-up is recorded.

## Waiting on others

- **Score the real STDM: the ground-truth rung.**
  - **What:** score the STDM's base and fine-tuned checkpoints on the reference, to measure what a
    real synthetic set gained per scene type.
  - **Blocked on the team:**
    - Which model is the STDM? Candidates in `imp_genai`:
      - the H3 grid model, which is camera-conditioned with Plücker rays (32 cameras × 17 time
        steps);
      - the H3 waypoint runs, which fill in a video between 2–6 given views.
    - Read access to the checkpoints. The waypoint LoRAs are owner-only and `xiaoteng/h3_grid_runs`
      is permission-denied.
    - Agreement to run their code.
  - **Note:** as of 2026-10-20 the grid model's docs say single-camera novel views were not learned
    yet at step 100, and its 50 training scenes had no held-out split.

## Done

None yet.
