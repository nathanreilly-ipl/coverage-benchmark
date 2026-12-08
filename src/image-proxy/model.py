"""The image proxy: Stable Diffusion 1.5 inpainting, scored on the half of a photo it cannot see.

What the denoiser takes (as the model was trained):
- the noisy latent of the photo (4 channels, 64 x 64 for a 512 px photo);
- the mask at latent size (1 channel, 1 = hidden);
- the VAE latent of the photo with the hidden part greyed out (4 channels);
- a text embedding: one fixed empty prompt here, so content has to come from the pixels.

It predicts the noise. Diffusion: x_t = sqrt(a_t) x0 + sqrt(1 - a_t) eps, loss = (eps_hat - eps)^2.

Masks are halves: MASKS[k] hides the left, right, top or bottom half. Latents are cached by encode.py
as [photo, 5, 4, 64, 64]: the whole photo, then the photo with each half greyed out.

LoRA: low-rank adapters on every linear layer of the transformer blocks (attention q, k, v, out and
the feed-forward pair), B zero at the start so the model begins as pretrained. The base weights, VAE
and text encoder stay frozen.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path("/mnt/data/nathan.reilly/image-proxy")
MODEL = ROOT / "models" / "sd15-inpainting"          # stable-diffusion-v1-5/stable-diffusion-inpainting, fp16 safetensors
DEV = "cuda"
SIZE = 512
LAT = SIZE // 8
SCALE = 0.18215                                       # the VAE's latent scaling
MASKS = ("left", "right", "top", "bottom")
LEVELS = [200, 400, 600, 800]                         # timesteps scored (of 1000)
LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")


def mask_latent(k: int, device=DEV) -> torch.Tensor:
    """(1, LAT, LAT), 1 on the hidden half."""
    m = torch.zeros(1, LAT, LAT, device=device)
    h = LAT // 2
    if MASKS[k] == "left":
        m[:, :, :h] = 1
    elif MASKS[k] == "right":
        m[:, :, h:] = 1
    elif MASKS[k] == "top":
        m[:, :h] = 1
    else:
        m[:, h:] = 1
    return m


def mask_pixels(k: int) -> np.ndarray:
    """(SIZE, SIZE) bool, True on the hidden half."""
    return mask_latent(k, "cpu")[0].repeat_interleave(8, 0).repeat_interleave(8, 1).numpy() > 0.5


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x, *a, **k):
        return self.base(x) + (x @ self.lora_A.to(x.dtype).T @ self.lora_B.to(x.dtype).T) * self.scale


def add_lora(unet: nn.Module, rank: int, alpha: float) -> list[nn.Parameter]:
    for p in unet.parameters():
        p.requires_grad_(False)
    todo = [(n, m) for n, m in unet.named_modules()
            if isinstance(m, nn.Linear) and "transformer_blocks" in n and n.endswith(LORA_TARGETS)]
    for name, lin in todo:
        *path, attr = name.split(".")
        parent = unet
        for p in path:
            parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
        if attr.isdigit():
            parent[int(attr)] = LoRALinear(lin, rank, alpha)
        else:
            setattr(parent, attr, LoRALinear(lin, rank, alpha))
    return [p for n, p in unet.named_parameters() if "lora_" in n]


def lora_state(unet: nn.Module) -> dict:
    return {n: p.detach().to(torch.bfloat16).cpu() for n, p in unet.named_parameters() if "lora_" in n}


class Inpaint:
    def __init__(self, vae: bool = False):
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        self.unet = UNet2DConditionModel.from_pretrained(MODEL, subfolder="unet", variant="fp16", torch_dtype=torch.float32).to(DEV).eval()
        sched = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler")
        self.alphas = sched.alphas_cumprod.to(DEV)                              # (1000,)
        self.ctx = self._empty_prompt()
        self.vae = (AutoencoderKL.from_pretrained(MODEL, subfolder="vae", variant="fp16", torch_dtype=torch.float32).to(DEV).eval()
                    if vae else None)
        self.has_lora = False

    def _empty_prompt(self) -> torch.Tensor:
        cache = ROOT / "models" / "empty_prompt.pt"
        if cache.exists():
            return torch.load(cache, weights_only=True).to(DEV)
        from transformers import CLIPTextModel, CLIPTokenizer
        tok = CLIPTokenizer.from_pretrained(MODEL, subfolder="tokenizer")
        enc = CLIPTextModel.from_pretrained(MODEL, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float32).to(DEV)
        ids = tok([""], padding="max_length", max_length=tok.model_max_length, return_tensors="pt").input_ids.to(DEV)
        with torch.no_grad():
            ctx = enc(ids)[0].float().cpu()                                      # 1, 77, 768
        torch.save(ctx, cache)
        return ctx.to(DEV)

    def load_lora(self, path: Path | None, rank: int, alpha: float):
        """Wrap the denoiser once; load a run's weights, or zero them (path None: the pretrained model)."""
        if not self.has_lora:
            add_lora(self.unet, rank, alpha)
            self.has_lora = True
        if path is None:
            for n, p in self.unet.named_parameters():
                if "lora_B" in n:
                    p.data.zero_()
        else:
            sd = torch.load(path, weights_only=True)
            res = self.unet.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
            assert not res.unexpected_keys, res.unexpected_keys
        self.unet.eval()

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, SIZE, SIZE) in [-1, 1] -> latents (B, 4, LAT, LAT), the posterior mean, scaled."""
        return self.vae.encode(images).latent_dist.mode() * SCALE

    @torch.no_grad()
    def decode(self, lat: torch.Tensor) -> np.ndarray:
        x = self.vae.decode(lat / SCALE).sample
        return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    def eps(self, xt: torch.Tensor, t: torch.Tensor, mask: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        """Predicted noise. xt, masked: (B, 4, LAT, LAT); mask: (B, 1, LAT, LAT); t: (B,) long."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.unet(torch.cat([xt, mask, masked], 1), t, encoder_hidden_states=self.ctx.expand(len(xt), -1, -1)).sample
        return out.float()

    def noised(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        a = self.alphas[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    @torch.no_grad()
    def sample(self, mask: torch.Tensor, masked: torch.Tensor, steps: int = 40, seed: int = 0) -> torch.Tensor:
        """Inpaint from noise with deterministic DDIM steps. The prompt is empty, so there is no
        guidance. Returns latents (B, 4, LAT, LAT)."""
        g = torch.Generator(device=DEV).manual_seed(seed)
        x = torch.randn(masked.shape, generator=g, device=DEV)
        ts = torch.linspace(999, 0, steps).round().long().tolist()
        for i, t in enumerate(ts):
            tt = torch.full((len(x),), t, device=DEV, dtype=torch.long)
            e = self.eps(x, tt, mask, masked)
            a = self.alphas[t]
            x0 = (x - (1 - a).sqrt() * e) / a.sqrt()
            if i + 1 < len(ts):
                a2 = self.alphas[ts[i + 1]]
                x = a2.sqrt() * x0 + (1 - a2).sqrt() * e
            else:
                x = x0
        return x
