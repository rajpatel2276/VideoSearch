"""SigLIP image/text embedder: fp16 on GPU, L2-normalised outputs."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _as_tensor(out) -> torch.Tensor:
    """Some transformers versions return a tensor, others a model-output object."""
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        v = getattr(out, attr, None)
        if v is not None:
            return v
    raise TypeError(f"Unexpected feature output type: {type(out)}")


class SigLIPEmbedder:
    def __init__(self, model_name: str, device: torch.device, fp16: bool = True):
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.dtype = torch.float16 if (fp16 and device.type == "cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, dtype=self.dtype).to(device).eval()

    @torch.inference_mode()
    def embed_images(self, frames: list[np.ndarray]) -> np.ndarray:
        inputs = self.processor(images=frames, return_tensors="pt")
        pixel = inputs["pixel_values"].to(self.device, self.dtype)
        feats = _as_tensor(self.model.get_image_features(pixel_values=pixel))
        return F.normalize(feats.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def embed_text(self, texts: list[str]) -> np.ndarray:
        # SigLIP was trained on lowercase text padded to 64 tokens
        inputs = self.processor(
            text=[t.lower() for t in texts],
            padding="max_length", max_length=64, truncation=True, return_tensors="pt",
        )
        ids = inputs["input_ids"].to(self.device)
        feats = _as_tensor(self.model.get_text_features(input_ids=ids))
        return F.normalize(feats.float(), dim=-1).cpu().numpy()