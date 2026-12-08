"""The proxy model: Wan2.1-Fun-V1.1-1.3B-Control-Camera (Apache-2.0), through VideoX-Fun.

Runs in its own environment (src/proxy-model/.venv, git-ignored), with VideoX-Fun at a pinned
commit (vendor/VideoX-Fun @ e8c314f) and the weights at a pinned revision
(models/Wan2.1-Fun-V1.1-1.3B-Control-Camera, HF revision ec24a603).

What the model sees, as in VideoX-Fun's camera training (scripts/wan2.1_fun/train_control.py):
- x: the noisy video latents. Flow matching: x_t = (1 - sigma) x0 + sigma eps, and the model
  predicts v = eps - x0 at timestep t = 1000 sigma;
- y: the start image's latent in the first latent frame, zeros elsewhere;
- y_camera: per-pixel Plücker rays (6 channels) of each frame's camera relative to the first, the
  first frame repeated 4 times so frames group by 4 like the VAE's;
- clip_fea: CLIP image features of the start image; context: a fixed text prompt (T5).

A reference target is scored as its own clip of 5 frames: the input image, then the target held for
4 frames (one latent frame). The loss is taken on the target's latent only, so the model predicts
the target from the input alone.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("/mnt/data/nathan.reilly/proxy-model")
VENDOR = ROOT / "vendor" / "VideoX-Fun"
MODEL = ROOT / "models" / "Wan2.1-Fun-V1.1-1.3B-Control-Camera"
sys.path.insert(0, str(VENDOR))

SIZE = (480, 720)                      # H, W: 3:2, multiples of 16
PROMPT = "A static scene filmed by a moving camera."
NEGATIVE = "blurry, low quality, distorted, overexposed, static frame, text, watermark"
DEV = "cuda"
DTYPE = torch.bfloat16


def plucker(K: np.ndarray, rel_c2w: np.ndarray, size=SIZE, device="cpu") -> torch.Tensor:
    """Plücker rays (F, 6, H, W) as VideoX-Fun's ray_condition: (o x d, d) with d the unit ray in
    world (= first camera) axes, pixel centres at +0.5."""
    H, W = size
    j, i = torch.meshgrid(torch.arange(H, dtype=torch.float32, device=device) + 0.5,
                          torch.arange(W, dtype=torch.float32, device=device) + 0.5, indexing="ij")
    K = [[float(v) for v in row] for row in K]
    d = torch.stack([(i - K[0][2]) / K[0][0], (j - K[1][2]) / K[1][1], torch.ones_like(i)], -1)
    d = d / d.norm(dim=-1, keepdim=True)                                   # H, W, 3
    out = []
    for c2w in rel_c2w:
        R = torch.as_tensor(np.asarray(c2w)[:3, :3], dtype=torch.float32, device=device)
        o = torch.as_tensor(np.asarray(c2w)[:3, 3], dtype=torch.float32, device=device)
        rd = d @ R.T
        ro = o.expand_as(rd)
        out.append(torch.cat([torch.cross(ro, rd, dim=-1), rd], -1).permute(2, 0, 1))
    return torch.stack(out)


def camera_latents(pl: torch.Tensor) -> torch.Tensor:
    """(F, 6, H, W) Plücker -> (1, 24, F_lat, H, W) as the pipeline arranges it."""
    v = pl.permute(1, 0, 2, 3)[None]                                       # 1, 6, F, H, W
    v = torch.cat([torch.repeat_interleave(v[:, :, :1], 4, dim=2), v[:, :, 1:]], dim=2).transpose(1, 2)
    b, f, c, h, w = v.shape
    v = v.contiguous().view(b, f // 4, 4, c, h, w).transpose(2, 3)
    return v.contiguous().view(b, f // 4, c * 4, h, w).transpose(1, 2)


class WanProxy:
    def __init__(self, with_pipeline: bool = False):
        from omegaconf import OmegaConf
        from videox_fun.models import AutoencoderKLWan, CLIPModel, WanTransformer3DModel
        cfg = OmegaConf.load(VENDOR / "config" / "wan2.1" / "wan_civitai.yaml")
        self.cfg = cfg
        self.transformer = WanTransformer3DModel.from_pretrained(
            str(MODEL), transformer_additional_kwargs=OmegaConf.to_container(cfg["transformer_additional_kwargs"]),
            low_cpu_mem_usage=True, torch_dtype=DTYPE).to(DEV).eval()
        self.vae = AutoencoderKLWan.from_pretrained(
            str(MODEL / cfg["vae_kwargs"]["vae_subpath"]), additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"])).to(DEV, DTYPE).eval()
        self.clip = CLIPModel.from_pretrained(str(MODEL / cfg["image_encoder_kwargs"]["image_encoder_subpath"])).to(DEV, DTYPE).eval()
        self.context, self.negative = self._prompt_embeds()
        self.patch = self.transformer.config.patch_size

    def _prompt_embeds(self):
        """T5 embeddings of the fixed prompts, computed once and cached (the 11 GB encoder is then freed)."""
        cache = ROOT / "models" / "prompt_cache.pt"
        if cache.exists():
            d = torch.load(cache, weights_only=True)
            if d.get("prompt") == PROMPT and d.get("negative") == NEGATIVE:
                return d["context"].to(DEV, DTYPE), d["negative_context"].to(DEV, DTYPE)
        from omegaconf import OmegaConf
        from transformers import AutoTokenizer
        from videox_fun.models import WanT5EncoderModel
        tk = AutoTokenizer.from_pretrained(str(MODEL / self.cfg["text_encoder_kwargs"]["tokenizer_subpath"]))
        te = WanT5EncoderModel.from_pretrained(
            str(MODEL / self.cfg["text_encoder_kwargs"]["text_encoder_subpath"]),
            additional_kwargs=OmegaConf.to_container(self.cfg["text_encoder_kwargs"]), low_cpu_mem_usage=True,
            torch_dtype=DTYPE).to(DEV).eval()
        out = []
        with torch.no_grad():
            for p in (PROMPT, NEGATIVE):
                ids = tk([p], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt")
                n = int(ids.attention_mask.sum())
                emb = te(ids.input_ids.to(DEV), attention_mask=ids.attention_mask.to(DEV))[0][0, :n]
                out.append(emb.float().cpu())
        del te
        torch.cuda.empty_cache()
        torch.save({"prompt": PROMPT, "negative": NEGATIVE, "context": out[0], "negative_context": out[1]}, cache)
        return out[0].to(DEV, DTYPE), out[1].to(DEV, DTYPE)

    @torch.no_grad()
    def encode(self, frames: np.ndarray) -> torch.Tensor:
        """(F, H, W, 3) uint8 -> latents (1, 16, F_lat, H/8, W/8)."""
        x = torch.as_tensor(frames, device=DEV).permute(3, 0, 1, 2)[None].to(DTYPE) / 127.5 - 1
        return self.vae.encode(x)[0].mode()

    @torch.no_grad()
    def clip_features(self, img: np.ndarray) -> torch.Tensor:
        t = torch.as_tensor(img, device=DEV).permute(2, 0, 1).to(DTYPE) / 127.5 - 1
        return self.clip([t[:, None]])

    @torch.no_grad()
    def velocity(self, x, t, y, y_cam, clip_fea, context=None) -> torch.Tensor:
        """Velocity prediction for a batch: x, y (B, 16, Fl, h, w); t (B,) in [0, 1000]; y_cam
        (B, 24, Fl, H, W); clip_fea (B, 257, C)."""
        B, _, Fl, h, w = x.shape
        seq_len = math.ceil(h * w / (self.patch[1] * self.patch[2]) * Fl)
        ctx = [self.context if context is None else context] * B
        with torch.autocast("cuda", dtype=DTYPE):
            return self.transformer(x=x, t=t, context=ctx, seq_len=seq_len, y=y, y_camera=y_cam, clip_fea=clip_fea)

    @torch.no_grad()
    def target_losses(self, input_img, target_img, K, rel_c2w, sigmas, noises) -> torch.Tensor:
        """Per-cell squared error of the predicted velocity on the target's latent.

        input_img, target_img: (H, W, 3) at SIZE; K at SIZE; rel_c2w: the target camera in the input
        camera's frame (translation already normalised); sigmas: (S,) noise levels; noises: (S, 16,
        2, h, w) fixed noise draws. Returns (S, h, w): squared error averaged over channels."""
        frames = np.stack([input_img] + [target_img] * 4)
        x0 = self.encode(frames)                                            # 1, 16, 2, h, w
        y = torch.zeros_like(x0)
        y[:, :, :1] = x0[:, :, :1]
        cams = np.stack([np.eye(4)] + [rel_c2w] * 4)
        ycam = camera_latents(plucker(K, cams)).to(DEV, DTYPE)              # 1, 24, 2, H, W
        clip_fea = self.clip_features(input_img)
        S = len(sigmas)
        sg = torch.as_tensor(sigmas, device=DEV, dtype=torch.float32).view(S, 1, 1, 1, 1)
        eps = noises.to(DEV, torch.float32)
        x0f = x0.float().expand(S, -1, -1, -1, -1)
        xt = ((1 - sg) * x0f + sg * eps).to(DTYPE)
        target = eps - x0f
        pred = self.velocity(xt, (sg.flatten() * 1000).to(DTYPE), y.expand(S, -1, -1, -1, -1),
                             ycam.expand(S, -1, -1, -1, -1), clip_fea.expand(S, -1, -1))
        err = (pred.float() - target) ** 2
        return err[:, :, 1].mean(1)                                         # S, h, w

    @torch.no_grad()
    def clip_losses(self, frames: np.ndarray, K, rel_c2ws, sigmas, noises, chunk: int = 10) -> torch.Tensor:
        """Per-cell squared velocity error on every latent frame after the first, for a real clip.

        frames: (F, H, W, 3) at SIZE, F = 4k + 1, frame 0 the input; rel_c2ws: (F, 4, 4) relative to
        frame 0; sigmas: (S,); noises: (S, 16, Fl, h, w). The whole clip is noised at one level, as in
        training, with the input supplied clean through y. Returns (S, Fl - 1, h, w)."""
        x0 = self.encode(frames)                                            # 1, 16, Fl, h, w
        y = torch.zeros_like(x0)
        y[:, :, :1] = x0[:, :, :1]
        ycam = camera_latents(plucker(K, rel_c2ws)).to(DEV, DTYPE)
        clip_fea = self.clip_features(frames[0])
        out = []
        for s in range(0, len(sigmas), chunk):
            sg = torch.as_tensor(sigmas[s:s + chunk], device=DEV, dtype=torch.float32).view(-1, 1, 1, 1, 1)
            n = len(sg)
            eps = noises[s:s + chunk].to(DEV, torch.float32)
            x0f = x0.float().expand(n, -1, -1, -1, -1)
            xt = ((1 - sg) * x0f + sg * eps).to(DTYPE)
            pred = self.velocity(xt, (sg.flatten() * 1000).to(DTYPE), y.expand(n, -1, -1, -1, -1),
                                 ycam.expand(n, -1, -1, -1, -1), clip_fea.expand(n, -1, -1))
            out.append(((pred.float() - (eps - x0f)) ** 2)[:, :, 1:].mean(1))
        return torch.cat(out)

    @torch.no_grad()
    def sample(self, input_img, K, rel_c2ws, steps: int = 40, guidance: float = 5.0, shift: float = 3.0, seed: int = 0) -> np.ndarray:
        """Generate the frames for a camera path from the input image: Euler steps of the flow
        (x_{s'} = x_s + (s' - s) v) on a shifted sigma schedule, with classifier-free guidance
        against the negative prompt. rel_c2ws: (F, 4, 4) with F = 4k + 1, the first the identity.
        Returns (F, H, W, 3) uint8."""
        F = len(rel_c2ws)
        H, W = SIZE
        Fl = (F - 1) // 4 + 1
        x0_in = self.encode(input_img[None])                                 # 1, 16, 1, h, w
        y = torch.zeros(1, 16, Fl, H // 8, W // 8, device=DEV, dtype=DTYPE)
        y[:, :, :1] = x0_in
        ycam = camera_latents(plucker(K, rel_c2ws)).to(DEV, DTYPE)
        clip_fea = self.clip_features(input_img)
        g = torch.Generator(device=DEV).manual_seed(seed)
        x = torch.randn(1, 16, Fl, H // 8, W // 8, device=DEV, generator=g, dtype=torch.float32)
        s = torch.linspace(1, 0, steps + 1)
        sig = shift * s / (1 + (shift - 1) * s)
        for i in range(steps):
            t = torch.full((1,), float(sig[i]) * 1000, device=DEV, dtype=DTYPE)
            vc = self.velocity(x.to(DTYPE), t, y, ycam, clip_fea).float()
            if guidance > 1:
                vu = self.velocity(x.to(DTYPE), t, y, ycam, clip_fea, context=self.negative).float()
                vc = vu + guidance * (vc - vu)
            x = x + (sig[i + 1] - sig[i]) * vc
        frames = self.vae.decode(x.to(DTYPE)).sample                           # 1, 3, F, H, W in [-1, 1]
        return ((frames[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
