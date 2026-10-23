"""CLIP image embeddings through OpenCLIP: the projected image embedding, L2-normalised, float32.

Default checkpoint apple/DFN5B-CLIP-ViT-H-14-378 (ViT-H/14 at 378 px, 1024 dims), pinned to a
revision. Its own preprocessing applies (from the checkpoint's open_clip_config.json: squash to
378 x 378, bicubic, CLIP mean and std). The weights load into OpenCLIP's built-in `architecture`,
which must equal the checkpoint's model config.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL_ID = "apple/DFN5B-CLIP-ViT-H-14-378"
REVISION = "01b771ed0d1395ca5ffdd279897d665ebe00dfd2"
ARCHITECTURE = "ViT-H-14-378-quickgelu"


class _Images(torch.utils.data.Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


def _one_thread(_worker_id: int) -> None:
    torch.set_num_threads(1)


class ClipEmbedder:
    def __init__(self, model_id: str = MODEL_ID, revision: str = REVISION, architecture: str = ARCHITECTURE,
                 device: str = "auto", batch: int | str = 32, workers: int | str = 8):
        self.model_id = model_id
        self.revision = revision
        self.architecture = architecture
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.batch = int(batch)
        self.workers = int(workers)
        self._model = self._transform = self._preprocess = None

    @property
    def tag(self) -> str:
        return f"{self.model_id.split('/')[-1]}@{self.revision[:8]}"

    def _load(self):
        if self._model is None:
            import open_clip
            from huggingface_hub import hf_hub_download
            from open_clip.factory import get_model_config
            cfg = json.loads(Path(hf_hub_download(self.model_id, "open_clip_config.json", revision=self.revision)).read_text())
            if cfg["model_cfg"] != get_model_config(self.architecture):
                raise ValueError(f"{self.model_id}@{self.revision[:8]}: model config differs from OpenCLIP's {self.architecture!r}")
            weights = hf_hub_download(self.model_id, "open_clip_pytorch_model.bin", revision=self.revision)
            pp = cfg["preprocess_cfg"]
            model, _, transform = open_clip.create_model_and_transforms(
                self.architecture, pretrained=weights, device=self.device, image_mean=tuple(pp["mean"]),
                image_std=tuple(pp["std"]), image_interpolation=pp.get("interpolation"),
                image_resize_mode=pp.get("resize_mode"))
            self._model, self._transform, self._preprocess = model.eval(), transform, pp
        return self._model, self._transform

    def provenance(self) -> dict:
        import open_clip
        self._load()
        return {"embedder": "clip", "model_id": self.model_id, "revision": self.revision,
                "architecture": self.architecture, "preprocess": self._preprocess, "output": "image_embeds",
                "normalize": "l2", "device": self.device, "torch": torch.__version__, "open_clip": open_clip.__version__}

    def embed(self, paths: list[Path]) -> np.ndarray:
        model, transform = self._load()
        loader = torch.utils.data.DataLoader(_Images(list(paths), transform), batch_size=self.batch,
                                             num_workers=self.workers, worker_init_fn=_one_thread,
                                             pin_memory=self.device.startswith("cuda"))
        out = []
        with torch.inference_mode():
            for pixels in loader:
                emb = model.encode_image(pixels.to(self.device))
                out.append(torch.nn.functional.normalize(emb, dim=-1).float().cpu().numpy())
        if not out:
            return np.zeros((0, model.visual.output_dim), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)
