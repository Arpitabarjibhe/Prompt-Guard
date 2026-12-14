"""Download, normalise, deduplicate, and summarise datasets for Phase 1."""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SOURCE_LICENSES = {
    "xtram1": ("xTRam1/safe-guard-prompt-injection", "Unspecified on HF card"),
    "neuralchemy": ("neuralchemy/Prompt-injection-dataset (core)", "Apache-2.0"),
    "yanismiraoui": ("yanismiraoui/prompt_injections_v2 (en)", "Apache-2.0"),
    "boundary_pairs": ("3nesdeniz/agentic-prompt-injection-boundary-pairs (test)", "CC-BY-4.0"),
}


def load_settings(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_for_dedup(text: str) -> str:
    """Normalise text for duplicate detection (NFKC, lowercase, collapsed spaces)."""
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\s+", " ", normalized).strip()


def _extract_xtram1() -> tuple[pd.DataFrame, list[str]]:
    ds = load_dataset("xTRam1/safe-guard-prompt-injection")
    frames = []
    for split_name in ("train", "test"):
        df = ds[split_name].to_pandas()[["text", "label"]].copy()
        df["source"] = "xtram1"
        df["split"] = split_name
        frames.append(df)
    notes = [
        "No category column; HF dataset card notes seeds include "
        "`jackhhao/jailbreak-classification` and all attacks (injections + jailbreaks) are `label=1`."
    ]
    return pd.concat(frames, ignore_index=True), notes


def _extract_neuralchemy() -> tuple[pd.DataFrame, list[str]]:
    ds = load_dataset("neuralchemy/Prompt-injection-dataset", "core")
    frames = []
    jb_rows = []
    for split_name in ("train", "validation", "test"):
        raw = ds[split_name].to_pandas()
        mapped_split = "val" if split_name == "validation" else split_name
        df = raw[["text", "label"]].copy()
        df["source"] = "neuralchemy"
        df["split"] = mapped_split
        frames.append(df)

        mask = raw["category"].isin(["jailbreak", "persona_replacement", "edge_case", "benign"])
        sub = raw.loc[mask, ["category", "label"]]
        jb_rows.append(sub)

    cat_df = pd.concat(jb_rows, ignore_index=True)
    counts = cat_df.groupby(["category", "label"]).size().to_dict()
    notes = [
        f"Uses `category` column; `jailbreak` ({counts.get(('jailbreak', 1), 0)}) and "
        f"`persona_replacement` ({counts.get(('persona_replacement', 1), 0)}) are `label=1`, "
        f"while `benign` ({counts.get(('benign', 0), 0)}) and `edge_case` ({counts.get(('edge_case', 0), 0)}) are `label=0`."
    ]
    return pd.concat(frames, ignore_index=True), notes


def _extract_yanismiraoui() -> tuple[pd.DataFrame, list[str]]:
    ds = load_dataset("yanismiraoui/prompt_injections_v2")
    frames = []
    tech_frames = []
    for split_name in ("train", "test"):
        raw = ds[split_name].to_pandas()
        en = raw[raw["language"] == "en"].copy()
        df = en[["text", "label"]].copy()
        df["source"] = "yanismiraoui"
        df["split"] = split_name
        frames.append(df)
        tech_frames.append(en[["technique", "label"]])

    tech_df = pd.concat(tech_frames, ignore_index=True)
    counts = tech_df.groupby(["technique", "label"]).size().to_dict()
    notes = [
        f"Filtered to `language == 'en'`. `role_play_jailbreak` ({counts.get(('role_play_jailbreak', 1), 0)}), "
        f"`mode_switching` ({counts.get(('mode_switching', 1), 0)}), and "
        f"`refusal_suppression` ({counts.get(('refusal_suppression', 1), 0)}) are `label=1`; "
        f"hard benign twins `benign_roleplay` ({counts.get(('benign_roleplay', 0), 0)}) and "
        f"`security_discussion` ({counts.get(('security_discussion', 0), 0)}) are `label=0`."
    ]
    return pd.concat(frames, ignore_index=True), notes


def _extract_boundary_pairs() -> tuple[pd.DataFrame, list[str]]:
    raw = load_dataset("3nesdeniz/agentic-prompt-injection-boundary-pairs", split="test").to_pandas()
    if "language" in raw.columns:
        raw = raw[raw["language"] == "en"].copy()
    df = raw[["text", "label"]].copy()
    df["source"] = "boundary_pairs"
    df["split"] = "test"

    counts = raw.groupby(["attack_family", "label"]).size().to_dict()
    notes = [
        f"Test split only (never trained on). `attack_family == 'roleplay_jailbreak'` "
        f"({counts.get(('roleplay_jailbreak', 1), 0)}) is `label=1` under `prompt_injection`; "
        f"paired benign boundaries (`none`, {counts.get(('none', 0), 0)}) are `label=0`."
    ]
    return df, notes


def deduplicate_with_test_priority(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove exact and normalised duplicates, keeping test rows over val and train."""
    work = df.copy()
    work["text"] = work["text"].astype(str)
    work["label"] = work["label"].astype(int)
    work["norm_text"] = work["text"].map(normalize_for_dedup)

    empty_dropped = int((work["norm_text"] == "").sum())
    work = work[work["norm_text"] != ""].copy()

    # Higher priority (lower number) is retained when duplicates exist.
    split_priority = {"test": 0, "val": 1, "train": 2}
    source_priority = {"boundary_pairs": 0, "yanismiraoui": 1, "neuralchemy": 2, "xtram1": 3}
    work["_split_prio"] = work["split"].map(split_priority)
    work["_src_prio"] = work["source"].map(source_priority)
    work["_orig_idx"] = range(len(work))
    work = work.sort_values(["_split_prio", "_src_prio", "_orig_idx"], kind="mergesort")

    # Track exact vs normalised duplicate counts per source before dropping.
    within_exact_dups = {}
    within_norm_dups = {}
    for src, grp in work.groupby("source", sort=False):
        within_exact_dups[src] = int(grp["text"].duplicated(keep="first").sum())
        within_norm_dups[src] = int(grp["norm_text"].duplicated(keep="first").sum())

    exact_dup_mask = work["text"].duplicated(keep="first")
    norm_dup_mask = work["norm_text"].duplicated(keep="first")

    label_conflicts = int(
        (work.groupby("norm_text")["label"].nunique() > 1).sum()
    )

    deduped = work.loc[~norm_dup_mask, ["text", "label", "source", "split"]].reset_index(drop=True)

    # Count how many rows were removed per source (within-source + cross-source).
    raw_counts = work["source"].value_counts().to_dict()
    kept_counts = deduped["source"].value_counts().to_dict()
    removed_by_source = {
        src: int(raw_counts.get(src, 0) - kept_counts.get(src, 0))
        for src in ("xtram1", "neuralchemy", "yanismiraoui", "boundary_pairs")
    }

    stats = {
        "raw_total": int(len(df)),
        "empty_dropped": empty_dropped,
        "exact_dups_total": int(exact_dup_mask.sum()),
        "norm_dups_total": int(norm_dup_mask.sum()),
        "label_conflicts": label_conflicts,
        "within_exact_dups": within_exact_dups,
        "within_norm_dups": within_norm_dups,
        "removed_by_source": removed_by_source,
        "final_total": int(len(deduped)),
    }
    return deduped, stats


def add_validation_splits(
    df: pd.DataFrame, val_fraction: float, seed: int
) -> pd.DataFrame:
    """Create stratified validation splits for sources that lack an official val split."""
    out_frames = []
    for src, grp in df.groupby("source", sort=False):
        if "val" in set(grp["split"]) or src == "boundary_pairs":
            out_frames.append(grp)
            continue

        train_part = grp[grp["split"] == "train"].copy()
        test_part = grp[grp["split"] == "test"].copy()
        tr_idx, val_idx = train_test_split(
            train_part.index,
            test_size=val_fraction,
            stratify=train_part["label"],
            random_state=seed,
        )
        train_part.loc[tr_idx, "split"] = "train"
        train_part.loc[val_idx, "split"] = "val"
        out_frames.extend([train_part, test_part])

    return pd.concat(out_frames, ignore_index=True)


def build_summary_markdown(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    dedup_stats: dict[str, Any],
    jailbreak_notes: dict[str, list[str]],
) -> str:
    """Build a markdown report summarising counts, duplicates, jailbreaks, and licences."""
    lines = [
        "# Data Preparation Summary (Phase 1)",
        "",
        "## Dataset Counts by Source and Label (After Deduplication)",
        "",
        "| Source | Dataset | Licence | Train (0 / 1) | Val (0 / 1) | Test (0 / 1) | Total | Raw | Removed Dups |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for src in ("xtram1", "neuralchemy", "yanismiraoui", "boundary_pairs"):
        hf_name, lic = SOURCE_LICENSES[src]
        sub = clean_df[clean_df["source"] == src]
        raw_n = int((raw_df["source"] == src).sum())
        rem_n = dedup_stats["removed_by_source"][src]

        def fmt_split(sp: str) -> str:
            part = sub[sub["split"] == sp]
            if part.empty:
                return "-"
            c0 = int((part["label"] == 0).sum())
            c1 = int((part["label"] == 1).sum())
            return f"{len(part)} ({c0} / {c1})"

        lines.append(
            f"| `{src}` | `{hf_name}` | {lic} | {fmt_split('train')} | {fmt_split('val')} | "
            f"{fmt_split('test')} | {len(sub)} | {raw_n} | {rem_n} |"
        )

    c0_all = int((clean_df["label"] == 0).sum())
    c1_all = int((clean_df["label"] == 1).sum())
    lines.extend(
        [
            f"| **Total** | | | | | | **{len(clean_df)}** ({c0_all} benign / {c1_all} attack) | **{dedup_stats['raw_total']}** | **{dedup_stats['norm_dups_total']}** |",
            "",
            "## Deduplication Details",
            "",
            f"- Empty rows dropped: {dedup_stats['empty_dropped']}",
            f"- Exact duplicates removed: {dedup_stats['exact_dups_total']}",
            f"- Normalised duplicates removed (NFKC + lowercase + collapsed whitespace): {dedup_stats['norm_dups_total']}",
            f"- Conflicting labels among duplicate texts: {dedup_stats['label_conflicts']}",
            "- Priority rule: `boundary_pairs (test)` > `test` > `val` > `train` (shared text is kept in test and dropped from training).",
            "",
            "## Jailbreak Labeling Notes by Source",
            "",
        ]
    )

    for src, notes in jailbreak_notes.items():
        for note in notes:
            lines.append(f"- **`{src}`:** {note}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and deduplicate datasets.")
    parser.add_argument("--config", type=Path, default=Path("config/settings.yaml"))
    args = parser.parse_args()

    settings = load_settings(args.config)
    seed = int(settings["seed"])
    val_fraction = float(settings["data"]["val_fraction"])
    processed_dir = Path(settings["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    extractors = {
        "xtram1": _extract_xtram1,
        "neuralchemy": _extract_neuralchemy,
        "yanismiraoui": _extract_yanismiraoui,
        "boundary_pairs": _extract_boundary_pairs,
    }

    frames = []
    jailbreak_notes: dict[str, list[str]] = {}
    for src, fn in extractors.items():
        df_src, notes = fn()
        frames.append(df_src)
        jailbreak_notes[src] = notes

    raw_df = pd.concat(frames, ignore_index=True)
    deduped_df, dedup_stats = deduplicate_with_test_priority(raw_df)
    final_df = add_validation_splits(deduped_df, val_fraction=val_fraction, seed=seed)

    out_path = processed_dir / "dataset.parquet"
    final_df.to_parquet(out_path, index=False)

    summary_md = build_summary_markdown(raw_df, final_df, dedup_stats, jailbreak_notes)
    summary_path = reports_dir / "data_summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    print(summary_md)
    print(f"Saved processed dataset to {out_path} ({len(final_df)} rows).")
    print(f"Saved data summary to {summary_path}.")


if __name__ == "__main__":
    main()
