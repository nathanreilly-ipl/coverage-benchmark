"""Person detection: RT-DETR (ResNet-50, Objects365 + COCO) person boxes per image.

Columns: max_score (highest person score), count (person boxes scoring at least `floor`),
max_area (largest of those boxes as a fraction of the image). Scores are stored, not decisions:
the threshold belongs to the filter stage.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from ..base import Annotator

MODEL_ID = "PekingU/rtdetr_r50vd_coco_o365"
REVISION = "457857cec8ac28ddede40ecee9eed2beca321af8"


class _Images(torch.utils.data.Dataset):
    def __init__(self, paths: list[Path], processor):
        self.paths = paths
        self.processor = processor

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
            pixels = self.processor(images=im, return_tensors="pt")["pixel_values"][0]
            return pixels, torch.tensor([im.height, im.width])


def _one_thread(_worker_id: int) -> None:
    torch.set_num_threads(1)


class PersonAnnotator(Annotator):
    name = "person"
    columns = ("max_score", "count", "max_area")

    def __init__(self, model_id: str = MODEL_ID, revision: str = REVISION, device: str = "auto",
                 batch: int | str = 32, workers: int | str = 8, floor: float | str = 0.3):
        self.model_id, self.revision = model_id, revision
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.batch, self.workers, self.floor = int(batch), int(workers), float(floor)
        self._model = None

    def identity(self) -> dict:
        return {"model_id": self.model_id, "revision": self.revision, "floor": self.floor}

    def provenance(self) -> dict:
        import transformers
        return {**self.identity(), "device": self.device, "torch": torch.__version__,
                "transformers": transformers.__version__}

    def _load(self):
        if self._model is None:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
            self._processor = AutoImageProcessor.from_pretrained(self.model_id, revision=self.revision)
            self._model = AutoModelForObjectDetection.from_pretrained(self.model_id, revision=self.revision).to(self.device).eval()
            self._person = next(i for i, n in self._model.config.id2label.items() if n == "person")
        return self._processor, self._model

    def annotate(self, paths: list[Path]) -> list[dict]:
        processor, model = self._load()
        loader = torch.utils.data.DataLoader(_Images(list(paths), processor), batch_size=self.batch,
                                             num_workers=self.workers, worker_init_fn=_one_thread)
        out = []
        with torch.inference_mode():
            for pixels, sizes in loader:
                outputs = model(pixel_values=pixels.to(self.device))
                results = processor.post_process_object_detection(outputs, target_sizes=sizes.to(self.device), threshold=0.0)
                for res, (h, w) in zip(results, sizes.tolist()):
                    person = res["labels"] == self._person
                    scores, boxes = res["scores"][person], res["boxes"][person]
                    strong = scores >= self.floor
                    areas = ((boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)) / (h * w)
                    out.append({"max_score": float(scores.max()) if len(scores) else 0.0,
                                "count": int(strong.sum()),
                                "max_area": float(areas[strong].max()) if strong.any() else 0.0})
        return out
