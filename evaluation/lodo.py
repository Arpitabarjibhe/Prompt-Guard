"""Run Stage B Leave-One-Dataset-Out (LODO) evaluation on CPU."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.layers.rules import RuleEngine
from evaluation.evaluate import (
    EvalRow,
    _load_classifier_and_threshold,
    evaluate_predictor,
    format_markdown_table,
    load_settings,
)

LODO_FOLDS = (
    ("xtram1", "models/lodo_holdout_xtram1", ("neuralchemy", "yanismiraoui")),
    ("neuralchemy", "models/lodo_holdout_neuralchemy", ("xtram1", "yanismiraoui")),
    ("yanismiraoui", "models/lodo_holdout_yanismiraoui", ("xtram1", "neuralchemy")),
)


def evaluate_lodo_fold(
    df: pd.DataFrame,
    settings: dict,
    engine: RuleEngine,
    holdout_source: str,
    model_dir: Path,
    train_sources: tuple[str, str],
) -> tuple[list[EvalRow], float]:
    """Evaluate one LODO fold on its held-out test split and held-out boundary_pairs."""
    clf, threshold = _load_classifier_and_threshold(model_dir, settings)
    train_label = "+".join(train_sources)

    def predict_clf(text: str) -> tuple[int, bool, float]:
        score = clf.predict_score(text)
        return (1 if score >= threshold else 0), False, 0.0

    def predict_combined(text: str) -> tuple[int, bool, float]:
        res = engine.check(text)
        if res.matched and res.score >= engine.block_threshold:
            return 1, False, 0.0
        score = clf.predict_score(text)
        return (1 if score >= threshold else 0), False, 0.0

    rows: list[EvalRow] = []
    for target in (holdout_source, "boundary_pairs"):
        test_df = df[(df["source"] == target) & (df["split"] == "test")]
        rows.append(
            evaluate_predictor(
                test_df,
                predict_clf,
                mode=f"lodo({train_label}) classifier",
                dataset_name=target,
            )
        )
        rows.append(
            evaluate_predictor(
                test_df,
                predict_combined,
                mode=f"lodo({train_label}) rules+classifier",
                dataset_name=target,
            )
        )
    return rows, threshold


def upsert_report_section(report_path: Path, heading: str, section_body: str) -> None:
    """Insert or replace a top-level '## ' section inside reports/results.md."""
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
    parser = argparse.ArgumentParser(description="Evaluate Stage B LODO models on CPU.")
    parser.add_argument("--config", type=Path, default=ROOT / "config/settings.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/results.md")
    args = parser.parse_args()

    settings = load_settings(args.config)
    dataset_path = ROOT / settings["data"]["processed_dir"] / "dataset.parquet"
    df = pd.read_parquet(dataset_path)

    rules_cfg = settings["rules"]
    engine = RuleEngine.from_yaml(
        ROOT / rules_cfg["file"],
        block_threshold=float(rules_cfg["block_threshold"]),
    )

    all_rows: list[EvalRow] = []
    threshold_notes: list[str] = []

    for holdout_source, rel_model_dir, train_sources in LODO_FOLDS:
        model_dir = ROOT / rel_model_dir
        fold_rows, thresh = evaluate_lodo_fold(
            df=df,
            settings=settings,
            engine=engine,
            holdout_source=holdout_source,
            model_dir=model_dir,
            train_sources=train_sources,
        )
        all_rows.extend(fold_rows)
        threshold_notes.append(
            f"- Hold out `{holdout_source}` (trained on `{'+'.join(train_sources)}`): "
            f"validation-tuned threshold = `{thresh:.2f}`"
        )

    section_lines = [
        "## Stage B: Leave-One-Dataset-Out (LODO, CPU Inference)",
        "",
        "Each fold trains on two sources, tunes threshold strictly on their combined validation split, "
        "and evaluates on the held-out third source plus held-out `boundary_pairs`.",
        "",
        *threshold_notes,
        "",
        format_markdown_table(all_rows),
        "",
    ]
    section_text = "\n".join(section_lines)
    upsert_report_section(args.output, "Stage B: Leave-One-Dataset-Out (LODO, CPU Inference)", section_text)

    print(section_text)
    print(f"Updated {args.output}.")


if __name__ == "__main__":
    main()
