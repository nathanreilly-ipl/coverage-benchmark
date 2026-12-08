"""Held-out synthetic loss per room type, for several fine-tunes of one design.

train_lora.py logs one validation number per noise level. This recomputes it per val clip, with the
same fixed noise, so a leave-out run can be checked on the synthetic rooms it never trained on: if
leaving bedrooms out of training doesn't raise the loss on held-out synthetic bedrooms, the proxy isn't
learning room-type-specific content at this scale.

.venv/bin/python src/proxy-model/val_by_group.py dreamssl dreamssl dreamssl_seed1 dreamssl_no_bed_living
Out: phase2/report/val_by_group.json (per clip: group, kind, and each run's mean loss over the levels;
"pretrained" is the model with the LoRA zeroed)
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import proxy_wan as P  # noqa: E402
import train_lora as T  # noqa: E402

STEP = 2000


@torch.no_grad()
def clip_loss(proxy, d) -> float:
    """Mean over T.LEVELS of the loss on latent frames 1-8, with the noise train_lora.val_loss uses."""
    x0, y, ycam, fea = T.inputs(proxy, d)
    g = torch.Generator(device="cpu").manual_seed(zlib.crc32(d["id"].encode()))
    eps = torch.randn((len(T.LEVELS), *x0.shape[1:]), generator=g).to(P.DEV)
    sg = torch.tensor(T.LEVELS, device=P.DEV).view(-1, 1, 1, 1, 1)
    tot = 0.0
    for s in range(0, len(T.LEVELS), 3):
        xt = ((1 - sg[s:s + 3]) * x0 + sg[s:s + 3] * eps[s:s + 3]).to(P.DTYPE)
        n = len(xt)
        pred = T.forward(proxy, xt, sg[s:s + 3], y.expand(n, -1, -1, -1, -1), ycam.expand(n, -1, -1, -1, -1), fea.expand(n, -1, -1))
        tot += float(((pred.float() - (eps[s:s + 3] - x0)) ** 2)[:, :, 1:].mean(dim=(1, 2, 3, 4)).log().sum())
    return tot / len(T.LEVELS)                                    # mean log loss


def main():
    design, runs = sys.argv[1], sys.argv[2:]
    val = [torch.load(f, weights_only=True) for f in T.files(design, "val")]
    proxy = P.WanProxy()
    del proxy.vae, proxy.clip
    cfg = json.loads((T.OUT / runs[0] / "config.json").read_text())
    T.add_lora(proxy.transformer, cfg["rank"], cfg["alpha"])      # B starts at zero: the pretrained model
    proxy.transformer.eval()
    rows = [{"id": d["id"], "group": d["group"], "kind": d["kind"]} for d in val]
    for name in ["pretrained", *runs]:
        if name != "pretrained":
            sd = torch.load(T.OUT / name / f"lora_step{STEP}.pt", weights_only=True)
            res = proxy.transformer.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
            assert not res.unexpected_keys
        for r, d in zip(rows, val):
            r[name] = clip_loss(proxy, d)
        print(name, "done", flush=True)
    out = T.OUT / "report" / "val_by_group.json"
    out.write_text(json.dumps(rows, indent=1))
    print(out)


if __name__ == "__main__":
    main()
