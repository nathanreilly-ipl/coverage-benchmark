"""DINOv2 image embeddings: the last layer's CLS token, L2-normalised, float32.

Pinned to the revision agentic-scenes used, with the same torchvision-backed image processor
(short side resized to 256, centre crop 224), so the vectors match its visual space.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL_ID = "facebook/dinov2-base"
REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"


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


class Dinov2Embedder:
    def __init__(self, model_id: str = MODEL_ID, revision: str = REVISION, device: str = "auto",
                 batch: int | str = 64, workers: int | str = 8):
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
            self._processor = AutoImageProcessor.from_pretrained(self.model_id, revision=self.revision, backend="torchvision")
            self._model = AutoModel.from_pretrained(self.model_id, revision=self.revision,
                                                    dtype=torch.float32).to(self.device).eval()
        return self._processor, self._model

    def provenance(self) -> dict:
        import transformers
        processor, _ = self._load()
        return {"embedder": "dinov2", "model_id": self.model_id, "revision": self.revision,
                "processor": type(processor).__name__, "token": "cls", "normalize": "l2",
                "device": self.device, "torch": torch.__version__, "transformers": transformers.__version__}

    def embed(self, paths: list[Path]) -> np.ndarray:
        processor, model = self._load()
        loader = torch.utils.data.DataLoader(_Images(list(paths), processor), batch_size=self.batch,
                                             num_workers=self.workers, worker_init_fn=_one_thread,
                                             pin_memory=self.device.startswith("cuda"))
        out = []
        with torch.inference_mode():
            for pixels in loader:
                cls = model(pixel_values=pixels.to(self.device)).last_hidden_state[:, 0]
                out.append(torch.nn.functional.normalize(cls, dim=-1).float().cpu().numpy())
        if not out:
            return np.zeros((0, model.config.hidden_size), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)
