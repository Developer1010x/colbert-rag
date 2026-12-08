"""Tests that need the downloaded ColBERTv2 checkpoint (skipped in CI)."""

import pytest
import torch

pytestmark = pytest.mark.needs_model


@pytest.fixture(scope="module")
def model():
    from colbert_rag.cli import COLBERT_DIR
    from colbert_rag.encoder import ColBERT

    return ColBERT.from_checkpoint(COLBERT_DIR)


def test_query_markers_and_mask_augmentation(model):
    ids, att = model.tokenize_queries(["what causes scurvy?"])
    assert ids.shape == (1, 32)
    assert ids[0, 0] == model.tok.cls_token_id and ids[0, 1] == model.q_id
    n_real = int(att[0].sum())
    assert torch.all(ids[0, n_real:] == model.tok.mask_token_id)
    assert not torch.any(ids == model.tok.pad_token_id)


def test_doc_marker_and_punctuation_mask(model):
    ids, _ = model.tokenize_docs(["Vitamin C, deficiency."])
    assert ids[0, 1] == model.d_id
    _, keep = model.doc_forward(["Vitamin C, deficiency."])
    comma = model.tok.convert_tokens_to_ids(",")
    assert not keep[0][ids[0] == comma].any()


def test_embeddings_are_normalised_and_relevant(model):
    q = model.encode_queries(["vitamin C deficiency causes scurvy"])[0]
    assert q.shape == (32, 128)
    assert torch.allclose(q.norm(dim=-1), torch.ones(32), atol=1e-4)
    emb, lens = model.encode_docs(
        [
            "Scurvy is a disease resulting from a lack of vitamin C.",
            "The stock market fell sharply on Monday.",
        ]
    )
    assert torch.allclose(emb.float().norm(dim=-1), torch.ones(len(emb)), atol=1e-2)
    from colbert_rag.maxsim import maxsim

    d0, d1 = emb[: lens[0]].float(), emb[lens[0] :].float()
    assert maxsim(q, d0) > maxsim(q, d1)


def test_inbatch_loss_is_low_for_pretrained_model(model):
    from colbert_rag.train import inbatch_loss

    qs = ["vitamin C and scurvy", "earthquake magnitude scale", "python programming language"]
    ds = [
        "Scurvy is caused by vitamin C deficiency.",
        "The Richter scale measures earthquakes.",
        "Python is a popular programming language.",
    ]
    with torch.no_grad():
        loss = inbatch_loss(model.query_forward(qs), *model.doc_forward(ds))
    assert loss.item() < torch.log(torch.tensor(3.0)).item()  # better than uniform guessing
