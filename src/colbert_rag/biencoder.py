"""Single-vector bi-encoder baseline: all-MiniLM-L6-v2 with mean pooling + L2 normalisation.

Implemented directly with `transformers` (mean of the last hidden states over non-padding tokens),
which is the pooling recipe that checkpoint was trained with.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .maxsim import l2_normalize


class BiEncoder:
    def __init__(self, model_dir: str | Path, device: torch.device, max_length: int = 256):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).to(device).eval()
        self.device, self.max_length = device, max_length

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            out.append(l2_normalize((h * m).sum(1) / m.sum(1).clamp_min(1e-9)).float().cpu())
        return torch.cat(out)
