"""Optional entry point for real pretrained HuggingFace models & Spoken-NarrativeQA.

Requires:
    pip install -r requirements-pretrained.txt

Downloads:
    - facebook/hubert-base-ls960 (patched with Token Fusion)
    - google/long-t5-tglobal-base (LongT5-TQA backbone)
"""

from __future__ import annotations

import argparse
import torch

from src.config import paper_config
from src.semantic.encoder import PretrainedHuBERTEncoder
from src.semantic.qa_model import PretrainedLongT5QA


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kmeans-path", type=str, default=None, help="Path to fitted K=100 joblib KMeans model.")
    parser.add_argument("--test-qa", action="store_true", help="Also load LongT5-TQA backbone for a text prompt test.")
    args = parser.parse_args()

    cfg = paper_config()
    encoder = PretrainedHuBERTEncoder(cfg.semantic, cfg.token_fusion, kmeans_path=args.kmeans_path)
    encoder.eval()

    # Dummy 2-second 16 kHz waveform check
    wav = torch.randn(1, 32_000)
    with torch.no_grad():
        units, hidden = encoder(wav)
    print(f"HuBERT+TokenFusion output -> units: {tuple(units.shape)}, hidden: {tuple(hidden.shape)}")

    if args.test_qa:
        qa = PretrainedLongT5QA(cfg.semantic)
        out = qa.generate_text("Passage: Paris is the capital of France. Question: What is the capital of France?")
        print(f"LongT5 answer: {out}")


if __name__ == "__main__":
    main()
