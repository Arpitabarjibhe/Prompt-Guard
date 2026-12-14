"""Fine-tune distilbert-base-uncased for prompt-injection detection and tune threshold on val."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TextClassificationDataset(Dataset):
    """Tokenized text dataset returning input_ids, attention_mask, and label."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int) -> None:
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_probs_chunked(
    model,
    tokenizer,
    texts: list[str],
    max_length: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Predict attack probabilities with overlapping-chunk max pooling."""
    encoded = tokenizer(
        texts,
        max_length=max_length,
        truncation=True,
        stride=stride,
        return_overflowing_tokens=True,
        padding=True,
        return_tensors="pt",
    )
    sample_mapping = encoded.pop("overflow_to_sample_mapping").tolist()
    num_chunks = encoded["input_ids"].size(0)
    scores = np.zeros(len(texts), dtype=np.float64)

    model.eval()
    with torch.no_grad():
        for start in range(0, num_chunks, batch_size):
            end = start + batch_size
            batch = {k: v[start:end].to(device) for k, v in encoded.items()}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            for offset, prob in enumerate(probs):
                orig_idx = int(sample_mapping[start + offset])
                if prob > scores[orig_idx]:
                    scores[orig_idx] = float(prob)
    return scores


def tune_threshold_on_val(y_val: np.ndarray, val_probs: np.ndarray) -> dict[str, float]:
    """Select the threshold in [0.10, 0.90] maximizing validation F1 (never touches test)."""
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.round(np.arange(0.10, 0.91, 0.02), 2):
        preds = (val_probs >= thresh).astype(int)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1 or (abs(score - best_f1) < 1e-9 and abs(thresh - 0.50) < abs(best_thresh - 0.50)):
            best_f1 = score
            best_thresh = float(thresh)

    preds = (val_probs >= best_thresh).astype(int)
    tn, fp, _, _ = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
    return {
        "best_threshold": best_thresh,
        "val_f1": float(f1_score(y_val, preds, zero_division=0)),
        "val_precision": float(precision_score(y_val, preds, zero_division=0)),
        "val_recall": float(recall_score(y_val, preds, zero_division=0)),
        "val_fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DistilBERT prompt-injection classifier.")
    parser.add_argument("--config", type=Path, default=ROOT / "config/settings.yaml")
    parser.add_argument("--train-sources", nargs="+", default=["xtram1"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    seed = int(settings["seed"])
    set_seed(seed)

    clf_cfg = settings["classifier"]
    base_model = str(clf_cfg["base_model"])
    max_length = int(clf_cfg["max_length"])
    stride = int(clf_cfg["stride"])
    output_dir = args.output_dir or (ROOT / clf_cfg["model_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = ROOT / settings["data"]["processed_dir"] / "dataset.parquet"
    df = pd.read_parquet(dataset_path)

    train_df = df[(df["source"].isin(args.train_sources)) & (df["split"] == "train")].reset_index(drop=True)
    val_df = df[(df["source"].isin(args.train_sources)) & (df["split"] == "val")].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError(f"Empty train or val split for sources={args.train_sources}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Training {base_model} on {args.train_sources} (train={len(train_df)}, val={len(val_df)}, device={device})")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2)
    model.to(device)

    train_ds = TextClassificationDataset(
        train_df["text"].astype(str).tolist(),
        train_df["label"].astype(int).tolist(),
        tokenizer,
        max_length=max_length,
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    y_val = val_df["label"].to_numpy(dtype=int)
    val_texts = val_df["text"].astype(str).tolist()
    best_epoch_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(**batch)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        val_probs = predict_probs_chunked(
            model, tokenizer, val_texts, max_length=max_length, stride=stride, batch_size=args.batch_size, device=device
        )
        val_f1_05 = float(f1_score(y_val, (val_probs >= 0.5).astype(int), zero_division=0))
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch {epoch}/{args.epochs} - train_loss={avg_loss:.4f} - val_f1@0.5={val_f1_05:.4f}")

        if val_f1_05 > best_epoch_f1:
            best_epoch_f1 = val_f1_05
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    # Reload best checkpoint and tune threshold on validation split only.
    best_model = AutoModelForSequenceClassification.from_pretrained(str(output_dir)).to(device)
    final_val_probs = predict_probs_chunked(
        best_model, tokenizer, val_texts, max_length=max_length, stride=stride, batch_size=args.batch_size, device=device
    )
    val_metrics = tune_threshold_on_val(y_val, final_val_probs)

    meta = {
        "base_model": base_model,
        "train_sources": args.train_sources,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_length": max_length,
        "stride": stride,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "device_used": str(device),
        "best_val_f1_at_05": best_epoch_f1,
        **val_metrics,
    }
    (output_dir / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved model and metadata to {output_dir}: {json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()
