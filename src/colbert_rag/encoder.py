"""ColBERT token encoder (Khattab & Zaharia, 2020, Sec. 3.1-3.2).

    E_q = Normalize(W . BERT("[CLS] [Q] q_1 .. q_l [MASK] .. [MASK]"))     fixed length N_q = 32
    E_d = Normalize(W . BERT("[CLS] [D] d_1 .. d_m [SEP]"))  minus punctuation tokens

W is a bias-free 768 -> 128 linear projection. The BERT body and W are initialised from the public
colbert-ir/colbertv2.0 checkpoint (MIT licence); the module below is this repository's own code and
only borrows the weights (the `colbert-ai` package is not used).

Marker tokens follow the reference checkpoint: [Q] = "[unused0]", [D] = "[unused1]". A placeholder
". " is prepended to the text so the tokenizer reserves position 1, which is then overwritten with
the marker id.
"""

from __future__ import annotations

import string
from pathlib import Path

import torch
from torch import nn

from .maxsim import l2_normalize

Q_MARKER, D_MARKER = "[unused0]", "[unused1]"


def default_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class ColBERT(nn.Module):
    def __init__(self, model_dir: str | Path, query_maxlen: int = 32, doc_maxlen: int = 180, dim: int = 128):
        super().__init__()
        from transformers import BertConfig, BertModel, BertTokenizerFast

        model_dir = Path(model_dir)
        self.tok = BertTokenizerFast.from_pretrained(model_dir)
        self.bert = BertModel(BertConfig.from_pretrained(model_dir), add_pooling_layer=False)
        self.linear = nn.Linear(self.bert.config.hidden_size, dim, bias=False)
        self.query_maxlen, self.doc_maxlen = query_maxlen, doc_maxlen
        self.q_id = self.tok.convert_tokens_to_ids(Q_MARKER)
        self.d_id = self.tok.convert_tokens_to_ids(D_MARKER)
        self.skiplist = {self.tok.encode(p, add_special_tokens=False)[0] for p in string.punctuation} | {
            self.tok.pad_token_id
        }

    @classmethod
    def from_checkpoint(cls, model_dir: str | Path, **kw) -> ColBERT:
        from safetensors.torch import load_file

        model = cls(model_dir, **kw)
        state = load_file(str(Path(model_dir) / "model.safetensors"))
        bert_state = {k.removeprefix("bert."): v for k, v in state.items() if k.startswith("bert.")}
        missing, unexpected = model.bert.load_state_dict(bert_state, strict=False)
        # ColBERT reads the last hidden states; the BERT pooler head is unused and position_ids is a buffer.
        unexpected = [u for u in unexpected if not u.startswith("pooler.") and u != "embeddings.position_ids"]
        missing = [m for m in missing if "position_ids" not in m]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
        model.linear.weight.data.copy_(state["linear.weight"])
        return model.eval()

    # ---- tokenisation ----------------------------------------------------------------------
    def tokenize_queries(self, queries: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tok(
            [". " + q for q in queries],
            padding="max_length",
            truncation=True,
            max_length=self.query_maxlen,
            return_tensors="pt",
        )
        ids, att = enc["input_ids"], enc["attention_mask"]
        ids[:, 1] = self.q_id
        # Query augmentation: pad with [MASK] instead of [PAD]. The [MASK] positions are not attended
        # to (attention_mask stays 0, matching the checkpoint's attend_to_mask_tokens=False), but
        # they still produce output embeddings that take part in MaxSim.
        ids[ids == self.tok.pad_token_id] = self.tok.mask_token_id
        return ids, att

    def tokenize_docs(self, docs: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tok(
            [". " + d for d in docs],
            padding="longest",
            truncation=True,
            max_length=self.doc_maxlen,
            return_tensors="pt",
        )
        ids, att = enc["input_ids"], enc["attention_mask"]
        ids[:, 1] = self.d_id
        return ids, att

    # ---- encoding --------------------------------------------------------------------------
    def _embed(self, ids: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
        h = self.bert(input_ids=ids, attention_mask=att).last_hidden_state
        return l2_normalize(self.linear(h))

    def query_forward(self, queries: list[str]) -> torch.Tensor:
        ids, att = self.tokenize_queries(queries)
        dev = self.linear.weight.device
        return self._embed(ids.to(dev), att.to(dev))  # (B, 32, 128); every position is kept

    def doc_forward(self, docs: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        ids, att = self.tokenize_docs(docs)
        dev = self.linear.weight.device
        emb = self._embed(ids.to(dev), att.to(dev))
        keep = att.bool() & ~torch.isin(ids, torch.tensor(sorted(self.skiplist)))
        return emb, keep.to(dev)  # (B, L, 128), (B, L) mask: no padding, no punctuation

    @torch.inference_mode()
    def encode_queries(self, queries: list[str], batch_size: int = 64) -> torch.Tensor:
        out = [
            self.query_forward(queries[i : i + batch_size]).float().cpu()
            for i in range(0, len(queries), batch_size)
        ]
        return torch.cat(out)

    @torch.inference_mode()
    def encode_docs(self, docs: list[str], batch_size: int = 32) -> tuple[torch.Tensor, list[int]]:
        """Returns packed (sum(doclens), 128) float16 embeddings and the per-document token counts."""
        # Sort by length so batches are padded as little as possible, then restore the order.
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
        vecs: list[torch.Tensor] = [torch.empty(0)] * len(docs)
        for s in range(0, len(docs), batch_size):
            idx = order[s : s + batch_size]
            emb, keep = self.doc_forward([docs[i] for i in idx])
            emb, keep = emb.half().cpu(), keep.cpu()
            for j, i in enumerate(idx):
                vecs[i] = emb[j][keep[j]]
        return torch.cat(vecs), [len(v) for v in vecs]
