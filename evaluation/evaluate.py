"""Evaluate firewall modes (rules baseline, classifier, combined, full) across test sets."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cache import LRUCache
from app.layers.classifier import PromptClassifier
from app.layers.judge import GeminiJudge
from app.layers.rules import RuleEngine
from app.logger import FirewallLogger
from app.pipeline import FirewallPipeline

TEST_SOURCES = ("xtram1", "neuralchemy", "yanismiraoui", "boundary_pairs")


@dataclass
class EvalRow:
    mode: str
    dataset: str
    n_samples: int
    precision: float
    recall: float
    f1: float
    fpr: float
    p50_ms: float
    p95_ms: float
    judge_rate_pct: float
    cost_per_1k_usd: float


def load_settings(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    latencies_ms: list[float],
    judge_calls: int,
    total_cost_usd: float,
    mode: str,
    dataset_name: str,
) -> EvalRow:
    """Compute classification, latency, and cost metrics from observed predictions."""
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    n = len(y_true)
    judge_rate_pct = (judge_calls / n * 100.0) if n > 0 else 0.0
    cost_per_1k = (total_cost_usd / n * 1000.0) if n > 0 else 0.0

    return EvalRow(
        mode=mode,
        dataset=dataset_name,
        n_samples=n,
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        judge_rate_pct=judge_rate_pct,
        cost_per_1k_usd=cost_per_1k,
    )


def evaluate_predictor(
    df: pd.DataFrame,
    predict_fn: Callable[[str], tuple[int, bool, float]],
    mode: str,
    dataset_name: str,
) -> EvalRow:
    """Run predict_fn(text) -> (pred_label, used_judge, cost_usd) over a test DataFrame."""
    y_true = df["label"].to_numpy(dtype=int)
    preds: list[int] = []
    latencies_ms: list[float] = []
    judge_calls = 0
    total_cost = 0.0

    for text in df["text"].astype(str):
        t0 = time.perf_counter()
        pred, used_judge, cost_usd = predict_fn(text)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        preds.append(int(pred))
        latencies_ms.append(elapsed_ms)
        if used_judge:
            judge_calls += 1
        total_cost += cost_usd

    return compute_metrics(
        y_true=y_true,
        y_pred=np.array(preds, dtype=int),
        latencies_ms=latencies_ms,
        judge_calls=judge_calls,
        total_cost_usd=total_cost,
        mode=mode,
        dataset_name=dataset_name,
    )


def format_markdown_table(rows: list[EvalRow]) -> str:
    """Format evaluation rows as a GitHub-flavored markdown table."""
    lines = [
        "| Mode | Test Set | N | Precision | Recall | F1 | FPR | p50 (ms) | p95 (ms) | Judge % | Cost / 1k ($) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.mode} | `{r.dataset}` | {r.n_samples} | {r.precision:.3f} | {r.recall:.3f} | "
            f"{r.f1:.3f} | {r.fpr:.3f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} | "
            f"{r.judge_rate_pct:.1f}% | ${r.cost_per_1k_usd:.4f} |"
        )
    return "\n".join(lines)


def _load_classifier_and_threshold(model_dir: Path, settings: dict) -> tuple[PromptClassifier, float]:
    meta_path = model_dir / "training_meta.json"
    if not model_dir.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Trained classifier not found at {model_dir}. "
            "Run `python training/train.py` (locally or via `training/colab.ipynb`) first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    threshold = float(meta["best_threshold"])
    clf_cfg = settings["classifier"]
    clf = PromptClassifier(
        model_dir=model_dir,
        max_length=int(clf_cfg["max_length"]),
        stride=int(clf_cfg["stride"]),
        batch_size=int(clf_cfg["batch_size"]),
    )
    return clf, threshold


def run_rules_baseline(df: pd.DataFrame, settings: dict) -> list[EvalRow]:
    """Evaluate rules-only baseline across all four test splits."""
    rules_cfg = settings["rules"]
    engine = RuleEngine.from_yaml(
        ROOT / rules_cfg["file"],
        block_threshold=float(rules_cfg["block_threshold"]),
    )

    def predict_rules(text: str) -> tuple[int, bool, float]:
        res = engine.check(text)
        pred = 1 if (res.matched and res.score >= engine.block_threshold) else 0
        return pred, False, 0.0

    return [
        evaluate_predictor(df[(df["source"] == src) & (df["split"] == "test")], predict_rules, "rules", src)
        for src in TEST_SOURCES
    ]


def run_classifier_only(
    df: pd.DataFrame, settings: dict, model_dir: Path
) -> tuple[list[EvalRow], float]:
    """Evaluate classifier-only across all four test splits using validation threshold."""
    clf, threshold = _load_classifier_and_threshold(model_dir, settings)

    def predict_clf(text: str) -> tuple[int, bool, float]:
        score = clf.predict_score(text)
        return (1 if score >= threshold else 0), False, 0.0

    rows = [
        evaluate_predictor(df[(df["source"] == src) & (df["split"] == "test")], predict_clf, "classifier", src)
        for src in TEST_SOURCES
    ]
    return rows, threshold


def run_rules_plus_classifier(
    df: pd.DataFrame, settings: dict, model_dir: Path
) -> tuple[list[EvalRow], float]:
    """Evaluate rules fast-path + classifier fallback across all four test splits."""
    rules_cfg = settings["rules"]
    engine = RuleEngine.from_yaml(
        ROOT / rules_cfg["file"],
        block_threshold=float(rules_cfg["block_threshold"]),
    )
    clf, threshold = _load_classifier_and_threshold(model_dir, settings)

    def predict_combined(text: str) -> tuple[int, bool, float]:
        res = engine.check(text)
        if res.matched and res.score >= engine.block_threshold:
            return 1, False, 0.0
        score = clf.predict_score(text)
        return (1 if score >= threshold else 0), False, 0.0

    rows = [
        evaluate_predictor(df[(df["source"] == src) & (df["split"] == "test")], predict_combined, "rules+classifier", src)
        for src in TEST_SOURCES
    ]
    return rows, threshold


def run_full_pipeline(
    df: pd.DataFrame, settings: dict, model_dir: Path
) -> tuple[list[EvalRow], bool, float, float]:
    """Evaluate full pipeline (rules -> classifier -> judge) without cache hits."""
    from dotenv import load_dotenv

    load_dotenv()
    rules_cfg = settings["rules"]
    engine = RuleEngine.from_yaml(
        ROOT / rules_cfg["file"],
        block_threshold=float(rules_cfg["block_threshold"]),
    )
    clf, _ = _load_classifier_and_threshold(model_dir, settings)
    judge_cfg = settings["judge"]
    judge = GeminiJudge(
        timeout_seconds=float(judge_cfg["timeout_seconds"]),
        max_input_chars=int(judge_cfg["max_input_chars"]),
        input_cost_per_1m_tokens=float(judge_cfg["input_cost_per_1m_tokens"]),
        output_cost_per_1m_tokens=float(judge_cfg["output_cost_per_1m_tokens"]),
    )
    low = float(settings["thresholds"]["low"])
    high = float(settings["thresholds"]["high"])

    with tempfile.TemporaryDirectory() as tmpdir:
        pipe = FirewallPipeline(
            rules=engine,
            classifier=clf,
            judge=judge,
            cache=LRUCache(max_size=0),
            logger=FirewallLogger(db_path=Path(tmpdir) / "eval.db", store_raw_text=False),
            low_threshold=low,
            high_threshold=high,
            config_fingerprint="eval-full",
        )

        def predict_full(text: str) -> tuple[int, bool, float]:
            outcome = pipe.check(text, source="user")
            pred = 1 if outcome.response.decision in ("block", "flag") else 0
            return pred, outcome.used_judge, outcome.cost_usd

        rows = [
            evaluate_predictor(df[(df["source"] == src) & (df["split"] == "test")], predict_full, "full", src)
            for src in TEST_SOURCES
        ]
    return rows, judge.is_configured, low, high


def _upsert_section(report_path: Path, heading: str, section_body: str) -> None:
    if report_path.exists():
        existing = report_path.read_text(encoding="utf-8")
        marker = f"## {heading}"
        if marker in existing:
            before, rest = existing.split(marker, 1)
            next_idx = rest.find("\n## ")
            after = rest[next_idx + 1 :] if next_idx != -1 else ""
            updated = before.rstrip() + "\n\n" + section_body.rstrip() + ("\n\n" + after.lstrip() if after else "\n")
        else:
            updated = existing.rstrip() + "\n\n" + section_body.rstrip() + "\n"
    else:
        updated = "# Evaluation Results\n\n" + section_body.rstrip() + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prompt injection firewall.")
    parser.add_argument("--config", type=Path, default=ROOT / "config/settings.yaml")
    parser.add_argument(
        "--mode",
        choices=["rules", "classifier", "rules_classifier", "stage_a", "full"],
        default="stage_a",
    )
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/results.md")
    args = parser.parse_args()

    settings = load_settings(args.config)
    dataset_path = ROOT / settings["data"]["processed_dir"] / "dataset.parquet"
    df = pd.read_parquet(dataset_path)
    model_dir = args.model_dir or (ROOT / settings["classifier"]["model_dir"])

    if args.mode == "full":
        full_rows, judge_ok, low, high = run_full_pipeline(df, settings, model_dir)
        judge_note = (
            f"Gemini judge enabled (`{settings['thresholds']['low']} <= score <= {settings['thresholds']['high']}`)."
            if judge_ok
            else f"`GEMINI_API_KEY` not set; uncertain band (`{low} <= score <= {high}`) fell back to `flag` (`$0.0000` cost)."
        )
        section = "\n".join(
            [
                "## Full Pipeline (Rules + Classifier + Judge, CPU Inference)",
                "",
                judge_note,
                "",
                format_markdown_table(full_rows),
                "",
            ]
        )
        _upsert_section(args.output, "Full Pipeline (Rules + Classifier + Judge, CPU Inference)", section)
        print(section)
        print(f"Updated {args.output}.")
        return

    sections = ["# Evaluation Results", ""]

    if args.mode in ("rules", "stage_a"):
        rules_rows = run_rules_baseline(df, settings)
        sections.extend(
            [
                "## Rules-Only Baseline",
                "",
                f"Evaluated on the held-out `test` split of each dataset (`rules.block_threshold = {settings['rules']['block_threshold']}`).",
                "",
                format_markdown_table(rules_rows),
                "",
            ]
        )

    if args.mode == "classifier":
        clf_rows, thresh = run_classifier_only(df, settings, model_dir)
        sections.extend(
            [
                "## Classifier Only",
                "",
                f"Validation-tuned threshold: `{thresh:.2f}`.",
                "",
                format_markdown_table(clf_rows),
                "",
            ]
        )

    if args.mode == "rules_classifier":
        comb_rows, thresh = run_rules_plus_classifier(df, settings, model_dir)
        sections.extend(
            [
                "## Rules + Classifier",
                "",
                f"Validation-tuned threshold: `{thresh:.2f}`.",
                "",
                format_markdown_table(comb_rows),
                "",
            ]
        )

    if args.mode == "stage_a":
        clf_rows, thresh = run_classifier_only(df, settings, model_dir)
        comb_rows, _ = run_rules_plus_classifier(df, settings, model_dir)
        sections.extend(
            [
                "## Stage A Comparison (Trained on `xtram1`, CPU Inference)",
                "",
                f"Classifier threshold tuned strictly on `xtram1` validation split: `{thresh:.2f}`.",
                "",
                format_markdown_table(rules_rows + clf_rows + comb_rows),
                "",
            ]
        )

    report = "\n".join(sections)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved results to {args.output}.")


if __name__ == "__main__":
    main()
