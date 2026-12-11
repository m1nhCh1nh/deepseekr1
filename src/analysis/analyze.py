"""Combine raw E1, E2, and E3 evaluations into one comparison report."""
import argparse
from pathlib import Path

import pandas as pd

from src.eval.analyze import load_rows, make_figures, rescore, summarize, usable


def collect_results(results_root, limit=None):
    results_root = Path(results_root)
    data = {}

    for experiment in ("e1", "e2", "e3"):
        for raw_path in sorted((results_root / experiment).glob("*__raw.jsonl")):
            rows = [row for row in load_rows(raw_path, limit) if usable(row)]
            if not rows:
                continue
            key = (rows[0]["model"], rows[0]["dataset"])
            if key in data:
                raise ValueError(f"Duplicate model/dataset results: {key[0]} / {key[1]}")
            data[key] = [rescore(row) for row in rows]

    if not data:
        raise FileNotFoundError(f"No usable *__raw.jsonl files found under {results_root}")

    table = pd.DataFrame([
        {"model": model, "dataset": dataset, **summarize(per_question)}
        for (model, dataset), per_question in data.items()
    ])
    return data, table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    results_root = Path(args.results)
    data, table = collect_results(results_root, args.limit)
    figures_dir = results_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_root / "summary_table.csv"
    table.to_csv(summary_path, index=False)
    figures = make_figures(data, table, figures_dir)

    columns = [
        "model", "dataset", "n_questions", "pass@1", "cons@1", "cons@4",
        "format_accuracy", "truncation_rate", "avg_generation_tokens",
        "avg_reflection_words",
    ]
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(table[columns].round(3).to_string(index=False))
    print(f"\nSaved combined table: {summary_path}")
    for figure in figures:
        print(f"Saved plot: {figure}")


if __name__ == "__main__":
    main()
