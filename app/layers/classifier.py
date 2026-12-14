"""CPU inference wrapper for the DistilBERT binary prompt-injection classifier."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class PromptClassifier:
    """Binary DistilBERT classifier with overlapping-chunk max pooling on CPU."""

    def __init__(
        self,
        model_dir: Path | str,
        max_length: int = 512,
        stride: int = 128,
        batch_size: int = 16,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.max_length = int(max_length)
        self.stride = int(stride)
        self.batch_size = int(batch_size)
        self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()

    def predict_score(self, text: str) -> float:
        """Return attack probability in [0, 1] for a single text (max over chunks)."""
        return self.predict_scores([text])[0]

    def predict_scores(self, texts: list[str]) -> list[float]:
        """Return attack probabilities in [0, 1] for a list of texts using overlapping chunks."""
        if not texts:
            return []

        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            truncation=True,
            stride=self.stride,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        sample_mapping = encoded.pop("overflow_to_sample_mapping").tolist()
        num_chunks = encoded["input_ids"].size(0)

        scores = [0.0] * len(texts)
        with torch.no_grad():
            for start in range(0, num_chunks, self.batch_size):
                end = start + self.batch_size
                batch = {
                    k: v[start:end].to(self.device) for k, v in encoded.items()
                }
                logits = self.model(**batch).logits
                probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
                for chunk_offset, prob in enumerate(probs):
                    orig_idx = int(sample_mapping[start + chunk_offset])
                    if prob > scores[orig_idx]:
                        scores[orig_idx] = float(prob)
        return scores
