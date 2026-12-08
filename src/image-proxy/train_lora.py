"""Fine-tune the image proxy on one design's training photos with a LoRA.

A step takes BATCH photos. Each gets a random hidden half, a random noise level (uniform over the
model's 1,000 timesteps) and noise; the loss is the squared error of the predicted noise over the
whole latent, as the model was trained. Photo order, masks, levels and noise depend only on the seed
and the step, so a rerun reproduces the run.

The training latents sit on the GPU (15,000 photos x 5 latents is 2.5 GB), so a step is one forward
and backward pass with no data loading.

A run keeps its state (LoRA, optimiser, step) in state.pt every CKPT steps, and when it is told to stop
(SIGTERM, as on a pre-emptible job) it saves the state after the current step and exits with 143. A
restarted run continues from that state with the same photo order and noise, and removes it when done.

.venv/bin/python src/image-proxy/train_lora.py RUN [--steps N] [--save-at 1000,2000] [--name NAME]
Out: ROOT/runs/NAME/{config.json, train.jsonl, lora_step<N>.pt}
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import designs as G  # noqa: E402
import model as M  # noqa: E402


CKPT = 500                    # steps between saved states


def training_latents(design: dict) -> tuple[torch.Tensor, list[str], list[str]]:
    """[photos, 5, 4, h, w] float16 on the GPU, with each photo's category and id.

    A leave-out design takes an equal share from the start of each included category's pool. A mixed
    or noise-field design takes designs.pool_indices() from the longer pool."""
    parts, cats, ids = [], [], []
    for c in D.TRAIN:
        meta = json.loads((M.ROOT / "latents" / f"{c}.json").read_text())
        lat = np.load(M.ROOT / "latents" / f"{c}.npy", mmap_mode="r")
        nt = meta["n_test"]
        if "counts" in design or "noise" in design:
            extra = np.load(M.ROOT / "latents" / f"{c}.extra.npy", mmap_mode="r")
            pool_ids = meta["ids"][nt:] + json.loads((M.ROOT / "latents" / f"{c}.extra.json").read_text())["ids"]
            assert len(pool_ids) == D.N_POOL_MAX and len(lat) - nt == D.N_POOL, (c, len(pool_ids))
            idx = G.pool_indices(design, c)
            base, more = idx[idx < D.N_POOL], idx[idx >= D.N_POOL] - D.N_POOL
            got = np.concatenate([lat[nt + base], extra[more]]) if len(idx) else np.zeros((0, *lat.shape[1:]), lat.dtype)
            ids += [pool_ids[i] for i in idx]
        elif c in design["leave_out"]:
            continue
        else:
            n = D.per_category(design["leave_out"])
            got = lat[nt:nt + n]
            assert len(got) == n, (c, len(got), n)
            ids += meta["ids"][nt:nt + n]
        parts.append(torch.from_numpy(np.ascontiguousarray(got)))
        cats += [c] * len(got)
    return torch.cat(parts).to(M.DEV), cats, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="a designs.py name")
    ap.add_argument("--name", default=None, help="output name (default: the run)")
    ap.add_argument("--steps", type=int, default=G.STEPS)
    ap.add_argument("--save-at", default="", help="extra steps to save the LoRA at, comma-separated")
    ap.add_argument("--lr", type=float, default=G.LR, help="learning rate (pilots; runs use designs.LR)")
    ap.add_argument("--ckpt", type=int, default=CKPT, help="steps between saved states")
    ap.add_argument("--sched", default=G.SCHED, choices=("constant", "cosine"), help="after a 100-step warm-up")
    a = ap.parse_args()
    design = G.design(a.run)
    seed = design["seed"]
    out = M.ROOT / "runs" / (a.name or a.run)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    lat, cats, ids = training_latents(design)
    net = M.Inpaint()
    params = M.add_lora(net.unet, G.RANK, G.ALPHA)
    net.unet.train()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    import math
    decay = (lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))) if a.sched == "cosine" else (lambda s: 1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * decay(s))
    per_cat = {c: cats.count(c) for c in D.TRAIN}
    cfg = {"run": a.run, **design, "steps": a.steps, "batch": G.BATCH, "rank": G.RANK, "alpha": G.ALPHA, "lr": a.lr, "sched": a.sched,
           "photos": len(lat), "categories": [c for c in D.TRAIN if per_cat[c]], "per_category": per_cat,
           "lora_params": sum(p.numel() for p in params)}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "train_ids.json").write_text(json.dumps(ids))
    print(json.dumps(cfg), flush=True)
    saves = {a.steps, *(int(s) for s in a.save_at.split(",") if s)}
    mlat = torch.stack([M.mask_latent(k) for k in range(4)])
    perms: dict[int, np.ndarray] = {}
    N = len(lat)
    start, state = 1, out / "state.pt"
    if state.exists():
        st = torch.load(state, weights_only=True)
        assert st["steps"] == a.steps and st["photos"] == len(lat), "state.pt is from a different run"
        res = net.unet.load_state_dict(st["lora"], strict=False)
        assert not res.unexpected_keys
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["step"] + 1
        print(f"continuing from step {start}", flush=True)

    def save_state(step: int):
        tmp = out / "state.pt.tmp"
        torch.save({"step": step, "steps": a.steps, "photos": len(lat), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "lora": {n: p.detach() for n, p in net.unet.named_parameters() if "lora_" in n}}, tmp)
        tmp.replace(state)

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    log = open(out / "train.jsonl", "a" if start > 1 else "w", buffering=1)
    t0, losses = time.time(), []
    for step in range(start, a.steps + 1):
        first = (step - 1) * G.BATCH
        idx = []
        for i in range(first, first + G.BATCH):                       # epoch-wise shuffles fixed by (seed, epoch)
            ep = i // N
            if ep not in perms:
                perms[ep] = np.random.default_rng([seed, ep]).permutation(N)
            idx.append(perms[ep][i % N])
        idx = torch.as_tensor(np.array(idx), device=M.DEV)
        g = torch.Generator(device=M.DEV).manual_seed(seed * 1_000_003 + step)
        k = torch.randint(0, 4, (G.BATCH,), generator=g, device=M.DEV)
        t = torch.randint(0, 1000, (G.BATCH,), generator=g, device=M.DEV)
        eps = torch.randn((G.BATCH, 4, M.LAT, M.LAT), generator=g, device=M.DEV)
        b = lat[idx].float()
        x0, masked = b[:, 0], b[torch.arange(G.BATCH), 1 + k]
        pred = net.eps(net.noised(x0, t, eps), t, mlat[k], masked)
        loss = ((pred - eps) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if step % 50 == 0:
            rec = {"step": step, "loss": round(float(np.mean(losses)), 5), "s_per_step": round((time.time() - t0) / (step - start + 1), 3),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            losses = []
            log.write(json.dumps(rec) + "\n")
            if step % 500 == 0:
                print(json.dumps(rec), flush=True)
        if step in saves:
            tmp = out / f"lora_step{step}.pt.tmp"
            torch.save(M.lora_state(net.unet), tmp)
            tmp.replace(out / f"lora_step{step}.pt")
        if step < a.steps and (stop or step % a.ckpt == 0):
            save_state(step)
            if stop:
                print(f"stopped at step {step}", flush=True)
                sys.exit(143)
    state.unlink(missing_ok=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
