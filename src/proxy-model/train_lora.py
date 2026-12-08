"""Phase 2: fine-tune the proxy on one design's training clips with a LoRA, scoring-identical inputs.

**What trains:** low-rank adapters (LoRA) on every linear layer of the 30 transformer blocks:
- self-attention q, k, v, o;
- cross-attention q, k, v, o, plus k_img and v_img for the CLIP image tokens;
- the feed-forward pair.

The base weights, the camera adapter (`control_adapter`), the VAE, CLIP and T5 stay frozen.
Defaults follow VideoX-Fun's camera LoRA script: rank 64, alpha 32, lr 1e-4.

**One step:** a clip from build_train_clips.py (latents, CLIP features, K, rel_c2w) goes through
exactly the path score_clips.py uses (proxy_wan.clip_losses):
- the input frame's latent goes in clean through y;
- Plücker rays come from the same cameras;
- the prompt is the same fixed one.

The noise level is drawn from Wan's training distribution (sigma = 5u / (1 + 4u), u uniform), and
the loss is the flow-matching MSE on latent frames 1 to 8.

**Resuming:** the state (LoRA weights, optimiser, schedule, step) is saved every --save-every steps, and a
run restarted in the same directory continues from it. Sample order and noise depend only on (seed, sample
index), so a resumed run matches an uninterrupted one. That makes pre-emptible Slurm jobs safe
(train_lora.sbatch). The control run (dl3dv) predates this and drew its samples from one running RNG.
--exclude-groups leaves training groups out, for leave-one-out ablations. --kinds keeps only some clip
kinds (rotation, walk). On SIGTERM the run saves its state after the current step and exits 143, which
process-host reads as interrupted and restarts.

**Monitoring:** val loss on the design's held-out scenes, at phase 1's six noise levels, with fixed
per-clip noise. It is measured before training (the zero-shot baseline) and every --val-every steps.
LoRA weights are saved at a quarter, half and all of the steps.

.venv/bin/python src/proxy-model/train_lora.py dreamssl [--steps 3000] [--accum 4]
Out: /mnt/data/nathan.reilly/proxy-model/phase2/<run>/{train.jsonl, val.jsonl, lora_step<N>.pt, config.json}
"""

from __future__ import annotations

import argparse
import json
import math
import random
import signal
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import proxy_wan as P  # noqa: E402

CLIPS = Path("/mnt/data/nathan.reilly/proxy-model/train_clips")
OUT = Path("/mnt/data/nathan.reilly/proxy-model/phase2")
TARGETS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
           "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "cross_attn.k_img", "cross_attn.v_img",
           "ffn.0", "ffn.2")
LEVELS = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
SHIFT = 5.0


class LoRALinear(nn.Module):
    """base(x) + scale * B A x, with B zero at the start so the model begins exactly as pretrained."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.to(x.dtype).T @ self.lora_B.to(x.dtype).T) * self.scale


def add_lora(tr: nn.Module, rank: int, alpha: float) -> list[nn.Parameter]:
    for p in tr.parameters():
        p.requires_grad_(False)
    for block in tr.blocks:
        for name in TARGETS:
            *path, attr = name.split(".")
            parent = block
            for k in path:
                parent = getattr(parent, k)
            setattr(parent, attr, LoRALinear(getattr(parent, attr), rank, alpha))
    return [p for n, p in tr.named_parameters() if "lora_" in n]


def lora_state(tr: nn.Module) -> dict:
    return {n: p.detach().to(torch.bfloat16).cpu() for n, p in tr.named_parameters() if "lora_" in n}


def load_lora(tr: nn.Module, path: Path, rank: int, alpha: float):
    """Wrap tr with LoRA layers and load saved weights (for scoring)."""
    add_lora(tr, rank, alpha)
    sd = torch.load(path, weights_only=True)
    missing = tr.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    tr.eval()


def files(design: str, split: str, exclude: set | None = None, kinds: set | None = None) -> list[Path]:
    rows = [json.loads(l) for l in open(CLIPS / design / "index.jsonl")]
    return [CLIPS / design / split / f"{r['id']}.pt" for r in rows if r["split"] == split
            and r["group"] not in (exclude or set()) and (not kinds or r["kind"] in kinds)]


def inputs(proxy: P.WanProxy, d: dict):
    """x0, y, y_camera, clip_fea for one saved clip, as clip_losses builds them."""
    x0 = d["latents"][None].to(P.DEV, torch.float32)
    y = torch.zeros_like(x0)
    y[:, :, :1] = x0[:, :, :1]
    ycam = P.camera_latents(P.plucker(d["K"], d["rel_c2w"], device=P.DEV)).to(P.DTYPE)
    return x0, y.to(P.DTYPE), ycam, d["clip_fea"][None].to(P.DEV, P.DTYPE)


def forward(proxy: P.WanProxy, xt, sig, y, ycam, fea):
    B, _, Fl, h, w = xt.shape
    seq_len = math.ceil(h * w / (proxy.patch[1] * proxy.patch[2]) * Fl)
    with torch.autocast("cuda", dtype=P.DTYPE):
        return proxy.transformer(x=xt, t=(sig.flatten() * 1000).to(P.DTYPE), context=[proxy.context] * B, seq_len=seq_len,
                                 y=y, y_camera=ycam, clip_fea=fea)


@torch.no_grad()
def val_loss(proxy: P.WanProxy, val: list[dict]) -> list[float]:
    """Mean loss per noise level over the val clips, with fixed noise per clip (seeded by its id)."""
    tot = np.zeros(len(LEVELS))
    for d in val:
        x0, y, ycam, fea = inputs(proxy, d)
        g = torch.Generator(device="cpu").manual_seed(zlib.crc32(d["id"].encode()))
        eps = torch.randn((len(LEVELS), *x0.shape[1:]), generator=g).to(P.DEV)
        sg = torch.tensor(LEVELS, device=P.DEV).view(-1, 1, 1, 1, 1)
        for s in range(0, len(LEVELS), 3):
            n = min(3, len(LEVELS) - s)
            xt = ((1 - sg[s:s + n]) * x0 + sg[s:s + n] * eps[s:s + n]).to(P.DTYPE)
            pred = forward(proxy, xt, sg[s:s + n], y.expand(n, -1, -1, -1, -1), ycam.expand(n, -1, -1, -1, -1),
                           fea.expand(n, -1, -1))
            err = ((pred.float() - (eps[s:s + n] - x0)) ** 2)[:, :, 1:].mean(dim=(1, 2, 3, 4))
            tot[s:s + n] += err.cpu().numpy()
    return (tot / len(val)).round(6).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design")
    ap.add_argument("--run", default=None, help="run name (default: the design)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-only", type=int, default=0, help="run this many steps, print timings, save nothing")
    ap.add_argument("--save-every", type=int, default=100, help="resume state every this many steps")
    ap.add_argument("--exclude-groups", default="", help="comma-separated training groups to leave out (ablations)")
    ap.add_argument("--val-clips", type=int, default=0, help="use only the first N val clips (quick tests)")
    ap.add_argument("--kinds", default="", help="comma-separated clip kinds to train on, e.g. rotation or walk (default: all)")
    a = ap.parse_args()
    run = OUT / (a.run or a.design)
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    train_files = files(a.design, "train", exclude=set(filter(None, a.exclude_groups.split(","))),
                        kinds=set(filter(None, a.kinds.split(","))))
    val_files = files(a.design, "val")[: a.val_clips or None]
    assert train_files, "no training clips left after the filters"
    val = [torch.load(f, weights_only=True) for f in val_files]
    proxy = P.WanProxy()
    del proxy.vae, proxy.clip                                   # latents and CLIP features are precomputed
    torch.cuda.empty_cache()
    params = add_lora(proxy.transformer, a.rank, a.alpha)
    proxy.transformer.gradient_checkpointing = True
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    cfg = {**vars(a), "train_clips": len(train_files), "val_clips": len(val_files), "lora_params": sum(p.numel() for p in params),
           "targets": TARGETS, "shift": SHIFT, "levels": LEVELS, "prompt": P.PROMPT}
    print(json.dumps(cfg), flush=True)
    if not a.time_only:
        (run / "config.json").write_text(json.dumps(cfg, indent=1))
    saves = {a.steps // 4, a.steps // 2, a.steps}

    start, pending = 1, 0
    state_path = run / "state.pt"
    if state_path.exists() and not a.time_only:
        st = torch.load(state_path, weights_only=False)
        named = dict(proxy.transformer.named_parameters())
        for n, v in st["lora"].items():
            named[n].data.copy_(v.to(named[n].device))
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["step"] + 1
        pending = st["step"] if st.get("pending") else 0       # stopped before that step's validation and save
        print(f"resumed at step {start}", flush=True)
    vlog = open(run / "val.jsonl", "a", buffering=1) if not a.time_only else None
    tlog = open(run / "train.jsonl", "a", buffering=1) if not a.time_only else None
    if vlog and start == 1:
        t0 = time.time()
        v = val_loss(proxy, val)
        vlog.write(json.dumps({"step": 0, "loss": v, "seconds": round(time.time() - t0, 1)}) + "\n")
        print(f"step 0 val {v} ({time.time() - t0:.0f} s)", flush=True)

    perms: dict[int, np.ndarray] = {}

    def sample_file(i: int) -> Path:
        """The i-th training sample: epoch-wise shuffles fixed by (seed, epoch), so a resumed run
        sees exactly the samples an uninterrupted one would."""
        ep = i // len(train_files)
        if ep not in perms:
            perms[ep] = np.random.default_rng([a.seed, ep]).permutation(len(train_files))
        return train_files[perms[ep][i % len(train_files)]]

    t0, losses = time.time(), []
    last = a.time_only or a.steps
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))    # asked to stop: save the state after this step

    def checkpoint(step: int):
        """A step's validation and LoRA save, where it has them."""
        if step % a.val_every == 0 or step in saves:
            tv = time.time()
            v = val_loss(proxy, val)
            vlog.write(json.dumps({"step": step, "loss": v, "seconds": round(time.time() - tv, 1)}) + "\n")
            print(f"step {step} val {v}", flush=True)
        if step in saves:
            torch.save(lora_state(proxy.transformer), run / f"lora_step{step}.pt")

    def save_state(step: int, pending: bool = False):
        tmp = run / "state.pt.tmp"
        torch.save({"step": step, "pending": pending, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "lora": {n: p.detach().cpu() for n, p in proxy.transformer.named_parameters() if "lora_" in n}}, tmp)
        tmp.replace(state_path)

    if pending:
        checkpoint(pending)
        save_state(pending)
    for step in range(start, last + 1):
        for m in range(a.accum):
            i = (step - 1) * a.accum + m
            d = torch.load(sample_file(i), weights_only=True)
            g = torch.Generator(device=P.DEV).manual_seed(a.seed * 1_000_003 + i)   # noise level and noise, per sample
            x0, y, ycam, fea = inputs(proxy, d)
            u = torch.rand(1, generator=g, device=P.DEV)
            sig = (SHIFT * u / (1 + (SHIFT - 1) * u)).view(1, 1, 1, 1, 1)
            eps = torch.randn(x0.shape, generator=g, device=P.DEV)
            xt = ((1 - sig) * x0 + sig * eps).to(P.DTYPE)
            pred = forward(proxy, xt, sig, y, ycam, fea)
            loss = ((pred.float() - (eps - x0)) ** 2)[:, :, 1:].mean()
            (loss / a.accum).backward()
            losses.append(loss.item())
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or a.time_only:
            rec = {"step": step, "loss": round(float(np.mean(losses)), 5), "grad_norm": round(float(gn), 4),
                   "lr": sched.get_last_lr()[0], "s_per_step": round((time.time() - t0) / (step - start + 1), 2),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            losses = []
            print(json.dumps(rec), flush=True)
            if tlog:
                tlog.write(json.dumps(rec) + "\n")
        if a.time_only:
            continue
        if stop and step < last:
            # asked to stop: save now and leave this step's validation and LoRA save to the restart,
            # since validation can outlast the grace period before a kill
            save_state(step, pending=True)
            print(f"stopped at step {step} on SIGTERM; state saved", flush=True)
            sys.exit(143)
        checkpoint(step)
        if step % a.save_every == 0 or step == last:
            save_state(step)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
