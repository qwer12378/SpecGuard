"""Aggregate per-setting MSE into the paper's method comparison columns."""

import argparse
import csv
import json
from pathlib import Path


ORDER = ("No correction", "Time domain affine correction", "δ-Adapter ORC-only",
         "SpecSta", "SpecSta-Bound", "SpecSta-Band", "SpecAda", "SpecGuard", "Oracle")


def summarize(rows):
    methods = sorted({row["method"] for row in rows},
                     key=lambda value: ORDER.index(value) if value in ORDER else len(ORDER))
    result = []
    for method in methods:
        values = [row["delta_mse_percent"] for row in rows if row["method"] == method]
        if not values:
            continue
        result.append({"method": method, "settings": len(values),
                       "avg_delta_mse": sum(values) / len(values),
                       "imp_percent": 100 * sum(value > 0 for value in values) / len(values),
                       "degr_percent": 100 * sum(value < 0 for value in values) / len(values),
                       "no_change_percent": 100 * sum(value == 0 for value in values) / len(values),
                       "worst_delta_mse": min(values)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for file in sorted(args.runs.rglob("metrics.json")):
        relative = file.relative_to(args.runs)
        if len(relative.parts) != 4:
            continue
        model, dataset, horizon = relative.parts[:3]
        report = json.loads(file.read_text(encoding="utf-8"))
        for method, metrics in report["methods"].items():
            rows.append({"model": model, "dataset": dataset,
                         "horizon": int(horizon.removeprefix("H")),
                         "method": method, "mse": metrics["mse"],
                         "delta_mse_percent": metrics["delta_mse_percent"],
                         "selected": report["selected"], "sas_percent": report["sas_percent"]})
    if not rows:
        parser.error(f"No metrics.json files found under {args.runs}")
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ("model", "dataset", "horizon", "method", "mse",
              "delta_mse_percent", "selected", "sas_percent")
    with (args.output / "per_setting.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    aggregate = summarize(rows)
    with (args.output / "main_table.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=aggregate[0].keys())
        writer.writeheader()
        writer.writerows(aggregate)
    lines = ["# Main results", "",
             "| Method | Settings | Avg. ΔMSE | Imp | Degr | No chg | Worst ΔMSE |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in aggregate:
        lines.append(f"| {row['method']} | {row['settings']} | "
                     f"{row['avg_delta_mse']:+.2f}% | {row['imp_percent']:.2f}% | "
                     f"{row['degr_percent']:.2f}% | {row['no_change_percent']:.2f}% | "
                     f"{row['worst_delta_mse']:+.2f}% |")
    (args.output / "main_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summarized {len(rows)} method results from {len(set((r['model'], r['dataset'], r['horizon']) for r in rows))} settings")


if __name__ == "__main__":
    main()
