"""SciFact evaluation: BM25 vs bi-encoder vs ColBERT exact vs ColBERT compressed + PLAID."""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .bm25 import BM25
from .data import BeirDataset
from .index import load_compressed, reconstruction_report
from .maxsim import ExactSearcher, pad_ragged
from .metrics import evaluate
from .plaid import PlaidConfig, PlaidSearcher

K = 100


def _timed_run(search, queries: list) -> tuple[list, list[float]]:
    """Run `search` once per query; return results and per-query wall-clock milliseconds."""
    results, ms = [], []
    for q in queries:
        t0 = time.perf_counter()
        results.append(search(q))
        ms.append((time.perf_counter() - t0) * 1000)
    return results, ms


def _lat(ms: list[float]) -> dict:
    return {"p50_ms": round(statistics.median(ms), 2), "p95_ms": round(float(np.percentile(ms, 95)), 2)}


def low_power_mode() -> str:
    try:
        out = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    for line in out.splitlines():
        if "lowpowermode" in line:
            return "on" if line.split()[-1] == "1" else "off"
    return "unknown"


def overlap_at_k(a: list[str], b: list[str], k: int = 10) -> float:
    return len(set(a[:k]) & set(b[:k])) / k


def run_eval(ds: BeirDataset, index_dir: Path, colbert, biencoder, out_dir: Path, nbits_list=(2, 1)) -> dict:
    qids = list(ds.queries)
    qtexts = [ds.queries[q] for q in qids]
    ids = ds.doc_ids
    docs = ds.doc_strings()
    meta = json.loads((index_dir / "meta.json").read_text())
    assert meta["doc_ids"] == ids, "index was built from a different corpus; run `make index`"
    rows: dict[str, dict] = {}
    runs: dict[str, dict[str, list[str]]] = {}

    def record(name, results, ms, size_bytes, extra=None):
        runs[name] = {q: [ids[i] for i in r] for q, r in zip(qids, results, strict=True)}
        rows[name] = {**evaluate(runs[name], ds.qrels), **_lat(ms), "index_mb": round(size_bytes / 2**20, 2)}
        rows[name].update(extra or {})
        print(
            f"{name:<28} nDCG@10={rows[name]['ndcg@10']:.4f}  R@100={rows[name]['recall@100']:.4f}  "
            f"p50={rows[name]['p50_ms']}ms  index={rows[name]['index_mb']}MB",
            flush=True,
        )

    # --- BM25 ---------------------------------------------------------------------------------
    bm25 = BM25(docs)
    res, ms = _timed_run(lambda q: bm25.search(q, K)[0].tolist(), qtexts)
    record("BM25 (ours)", res, ms, bm25.nbytes())

    # --- single-vector bi-encoder -------------------------------------------------------------
    t0 = time.perf_counter()
    dvec = biencoder.encode(docs)
    bi_index_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    qvec = biencoder.encode(qtexts)
    bi_q_ms = (time.perf_counter() - t0) * 1000 / len(qtexts)
    res, ms = _timed_run(lambda q: torch.topk(dvec @ q, K).indices.tolist(), list(qvec))
    record(
        "MiniLM-L6 bi-encoder",
        res,
        ms,
        dvec.numel() * 4,
        {"query_encode_ms": round(bi_q_ms, 2), "corpus_encode_s": round(bi_index_s, 1)},
    )

    # --- ColBERT exact ------------------------------------------------------------------------
    t0 = time.perf_counter()
    Q = colbert.encode_queries(qtexts)
    cb_q_ms = (time.perf_counter() - t0) * 1000 / len(qtexts)
    saved = torch.load(index_dir / "embeddings.pt")
    emb, doclens = saved["embeddings"], saved["doclens"]
    exact = ExactSearcher(*pad_ragged(emb, doclens))
    res, ms = _timed_run(lambda q: exact.search(q, K)[0].tolist(), list(Q))
    record(
        "ColBERTv2 exact (fp16)",
        res,
        ms,
        emb.numel() * 2,
        {"query_encode_ms": round(cb_q_ms, 2), "corpus_encode_s": meta["encode_seconds"]},
    )
    exact = None  # free the padded fp16 tensor before building PLAID searchers

    # --- ColBERT compressed + PLAID -----------------------------------------------------------
    compression = {}
    for nbits in nbits_list:
        index, stats = load_compressed(index_dir / f"plaid_{nbits}bit.pt")
        compression[f"{nbits}bit"] = {**reconstruction_report(index, emb), **stats}
        searcher = PlaidSearcher(index, PlaidConfig())
        res, ms = _timed_run(lambda q, s=searcher: s.search(q, K)[0].tolist(), list(Q))
        name = f"ColBERTv2 PLAID {nbits}-bit"
        record(name, res, ms, sum(index.nbytes().values()), {"query_encode_ms": round(cb_q_ms, 2)})
        ov = [overlap_at_k(runs[name][q], runs["ColBERTv2 exact (fp16)"][q]) for q in qids]
        rows[name]["overlap@10_vs_exact"] = round(sum(ov) / len(ov), 4)

    report = {
        "dataset": "BEIR SciFact (test)",
        "num_docs": len(ids),
        "num_queries": len(qids),
        "num_token_embeddings": meta["num_embeddings"],
        "hardware": {
            "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
            "torch": torch.__version__,
            "encode_device": str(colbert.linear.weight.device),
            "search_device": "cpu",
            "low_power_mode": low_power_mode(),
        },
        "plaid_config": PlaidConfig().__dict__,
        "results": rows,
        "compression": compression,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scifact.json").write_text(json.dumps(report, indent=2))
    (out_dir / "scifact.md").write_text(to_markdown(report))
    return report


def to_markdown(r: dict) -> str:
    hw = r["hardware"]
    lines = [
        f"# {r['dataset']}: {r['num_docs']} docs, {r['num_queries']} queries, "
        f"{r['num_token_embeddings']} ColBERT token embeddings",
        "",
        f"Hardware: {hw['machine']} / {hw['system']}, torch {hw['torch']}, "
        f"encoding on {hw['encode_device']}, search on {hw['search_device']}, "
        f"Low Power Mode {hw['low_power_mode']}.",
        "",
        "| Method | nDCG@10 | Recall@100 | Index size (MB) | Search p50 (ms) | Search p95 (ms) "
        "| Query encode (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, row in r["results"].items():
        lines.append(
            f"| {name} | {row['ndcg@10']:.4f} | {row['recall@100']:.4f} | {row['index_mb']} "
            f"| {row['p50_ms']} | {row['p95_ms']} | {row.get('query_encode_ms', '-')} |"
        )
    lines += [
        "",
        "| Codec | bytes/vector | vs fp16 | mean cosine(orig, decompressed) | p1 cosine | centroids |",
        "|---|---|---|---|---|---|",
    ]
    for name, c in r["compression"].items():
        lines.append(
            f"| {name} | {c['bytes_per_vector']} | {c['compression_ratio_vs_fp16']}x "
            f"| {c['mean_cosine']:.4f} | {c['p01_cosine']:.4f} | {c['num_centroids']} |"
        )
    return "\n".join(lines) + "\n"
