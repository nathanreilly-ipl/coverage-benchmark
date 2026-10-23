"""SigLIP image embeddings through transformers: the attention-pooled image embedding (the vector
SigLIP matches against captions), L2-normalised, float32.

Default checkpoint google/siglip2-so400m-patch14-384 (SigLIP 2, So400m ViT at 384 px, 1152 dims),
pinned to a revision, with its own image processor: squash to 384 x 384, bilinear, mean and std
0.5. Same squash-to-square input as the CLIP format, so the two differ by model, not framing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL_ID = "google/siglip2-so400m-patch14-384"
REVISION = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"


class _Images(torch.utils.data.Dataset):
    def __init__(self, paths: list[Path], processor):
        self.paths = paths
        self.processor = processor

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as im:
            return self.processor(images=im.convert("RGB"), return_tensors="pt")["pixel_values"][0]


def _one_thread(_worker_id: int) -> None:
    torch.set_num_threads(1)


class SiglipEmbedder:
    def __init__(self, model_id: str = MODEL_ID, revision: str = REVISION, device: str = "auto",
                 batch: int | str = 32, workers: int | str = 8):
        self.model_id = model_id
        self.revision = revision
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.batch = int(batch)
        self.workers = int(workers)
        self._processor = self._model = None

    @property
    def tag(self) -> str:
        return f"{self.model_id.split('/')[-1]}@{self.revision[:8]}"

    def _load(self):
        if self._model is None:
            from transformers import AutoImageProcessor, AutoModel
            self._processor = AutoImageProcessor.from_pretrained(self.model_id, revision=self.revision)
            self._model = AutoModel.from_pretrained(self.model_id, revision=self.revision,
                                                    dtype=torch.float32).to(self.device).eval()
        return self._processor, self._model

    def provenance(self) -> dict:
        import transformers
        processor, _ = self._load()
        return {"embedder": "siglip", "model_id": self.model_id, "revision": self.revision,
                "processor": type(processor).__name__, "output": "pooler_output", "normalize": "l2",
                "device": self.device, "torch": torch.__version__, "transformers": transformers.__version__}

    def embed(self, paths: list[Path]) -> np.ndarray:
        processor, model = self._load()
        loader = torch.utils.data.DataLoader(_Images(list(paths), processor), batch_size=self.batch,
                                             num_workers=self.workers, worker_init_fn=_one_thread,
                                             pin_memory=self.device.startswith("cuda"))
        out = []
        with torch.inference_mode():
            for pixels in loader:
                feats = model.get_image_features(pixel_values=pixels.to(self.device))
                feats = feats if isinstance(feats, torch.Tensor) else feats.pooler_output
                out.append(torch.nn.functional.normalize(feats, dim=-1).float().cpu().numpy())
        if not out:
            return np.zeros((0, model.config.vision_config.hidden_size), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)
