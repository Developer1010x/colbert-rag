#!/usr/bin/env bash
# Download BEIR SciFact and the two public checkpoints with curl (certificate checks stay on).
set -euo pipefail
cd "$(dirname "$0")/.."

HF=https://huggingface.co
fetch() {  # fetch <url> <dest>
  if [[ -s "$2" ]]; then echo "have $2"; return; fi
  mkdir -p "$(dirname "$2")"
  echo "get  $1"
  curl -sSfL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

# BEIR SciFact (5,183 abstracts, 300 test queries; CC BY-NC 2.0)
fetch https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip data/scifact.zip
[[ -f data/scifact/corpus.jsonl ]] || (cd data && unzip -oq scifact.zip)

# ColBERTv2 checkpoint (MIT licence) - weights are loaded into this repo's own model code
for f in config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt; do
  fetch "$HF/colbert-ir/colbertv2.0/resolve/main/$f" "models/colbertv2.0/$f"
done

# all-MiniLM-L6-v2 (Apache-2.0) - single-vector bi-encoder baseline
for f in config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt; do
  fetch "$HF/sentence-transformers/all-MiniLM-L6-v2/resolve/main/$f" "models/all-MiniLM-L6-v2/$f"
done
echo "data and models ready"
