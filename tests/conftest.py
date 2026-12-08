from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
HAS_MODEL = (ROOT / "models" / "colbertv2.0" / "model.safetensors").exists()
HAS_DATA = (ROOT / "data" / "scifact" / "corpus.jsonl").exists()


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "needs_model" in item.keywords and not HAS_MODEL:
            item.add_marker(pytest.mark.skip(reason="ColBERT checkpoint not downloaded (make data)"))
        if "needs_data" in item.keywords and not HAS_DATA:
            item.add_marker(pytest.mark.skip(reason="SciFact not downloaded (make data)"))


def unit(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g)
    return x / x.norm(dim=-1, keepdim=True)


@pytest.fixture
def clustered_corpus():
    """Synthetic 'documents': token vectors drawn around a few topic directions."""
    g = torch.Generator().manual_seed(1)
    topics = unit(16, 32, seed=2)
    doclens = torch.randint(5, 20, (60,), generator=g)
    vecs = []
    for n in doclens.tolist():
        t = topics[torch.randint(0, 16, (n,), generator=g)]
        v = t + 0.1 * torch.randn(n, 32, generator=g)  # token-centroid cosine ~0.85, like real ColBERT
        vecs.append(v / v.norm(dim=-1, keepdim=True))
    return torch.cat(vecs), doclens
