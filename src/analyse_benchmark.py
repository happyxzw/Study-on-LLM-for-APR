import argparse
import json
import glob
import os
import pandas as pd
import numpy as np
from collections import Counter,defaultdict
import csv
from math import comb

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def load_json_file(filepath):
    """Quick loader for JSON files."""
    with open(filepath) as f:
        return json.load(f)

def load_bug_categories(classification_file: str) -> dict:
    with open(classification_file) as f:
        data = json.load(f)

    # Support both benchmark files wrapped in `data` and flat mappings.
    entries = data.get("data", data) if isinstance(data, dict) else {}
    categories = {}
    for bug_name, info in entries.items():
        if not isinstance(info, dict) or "error" in info:
            continue
        category = info.get("category", info.get("category_name"))
        if category:
            categories[bug_name] = category
    return categories

def count_correctness(data):
    """Count generated patches and patch-level correctness per bug."""
    stats = {}
    for project, info in data.items():
        counts = {"plausible": 0, "wrong": 0, "uncompilable": 0, "timeout": 0}
        for patch in info.get("output", []):
            key = str(patch.get("correctness", "unknown"))
            if key in counts:
                counts[key] += 1
        counts["total_patches"] = sum(counts.values())
        stats[project] = counts
    return stats


def pass_at_k(correct, total, k):
    """Standard unbiased pass@k；候选不足 k 时把 k 截到 total，不再丢弃该 bug。"""
    if total <= 0 or k <= 0:
        return None
    k = min(k, total)
    if total - correct < k:
        return 1.0
    return 1.0 - comb(total - correct, k) / comb(total, k)


def calculate_pass_at_k(data, ks=(1, 5, 10)):
    """Calculate pass@k over bugs；候选为 0 的 bug 仍不参与。"""
    values = {k: [] for k in ks}
    enough = {k: 0 for k in ks}
    correct_patches = 0
    total_patches = 0
    for info in data.values():
        patches = info.get("output", [])
        total = len(patches)
        correct = sum(
            str(patch.get("correctness")) == "plausible" for patch in patches
        )
        correct_patches += correct
        total_patches += total
        for k in ks:
            if total >= k:
                enough[k] += 1
            value = pass_at_k(correct, total, k)
            if value is not None:
                values[k].append(value)

    return {
        "correct_patches": correct_patches,
        "total_patches": total_patches,
        **{
            f"pass@{k}": (sum(values[k]) / len(values[k]) if values[k] else None)
            for k in ks
        },
        **{f"pass@{k}_bugs": enough[k] for k in ks},
    }


def classify_result(row):
    """
    Decide final bug-level label.
    Order matters and follows standard APR evaluation logic.
    """
    if row["plausible"] > 0:
        return "plausible"
    elif row["wrong"] > 0:
        return "wrong"
    elif row["uncompilable"] > 0:
        return "uncompilable"
    elif row["timeout"] > 0:
        return "timeout"
    else:
        return "unknown"


def discover_result_files(results_dir):
    """Find validation files, preferring complete seed subdirectories."""
    all_files = sorted(
        glob.glob(os.path.join(results_dir, "**", "*_valid*.json"), recursive=True)
    )
    seed_dirs = sorted(
        path for path in glob.glob(os.path.join(results_dir, "seed_*"))
        if os.path.isdir(path)
    )
    if seed_dirs:
        seed_files = [
            path for path in all_files
            if any(os.path.commonpath([path, seed_dir]) == seed_dir
                   for seed_dir in seed_dirs)
        ]
        return seed_files
    return all_files

def get_seed(filepath):
    """Extract seed identifier from a result file path."""
    parts = os.path.normpath(filepath).split(os.sep)
    for part in parts:
        if part.startswith("seed_"):
            return part
    return "unknown"


def group_files_by_seed(filepaths):
    """Group result files belonging to the same random seed."""
    seed_groups = defaultdict(list)

    for filepath in filepaths:
        seed_groups[get_seed(filepath)].append(filepath)

    return dict(sorted(seed_groups.items()))


def aggregate_seed_results(group_files, ks=(1, 5, 10)):
    """
    Compute metrics independently for each seed, then aggregate
    across seeds using mean and sample standard deviation.
    """
    seed_groups = group_files_by_seed(group_files)

    seed_results = {}

    for seed, files in seed_groups.items():
        data = merge_result_files(files)

        _, table, count_cols, category_stats, pass_stats = process_data(
            data, seed, None
        )

        bug_counts = Counter(table["bug_label"])

        # Fault-level repair rate for this seed
        total_bugs = len(table)
        plausible_bugs = bug_counts.get("plausible", 0)

        seed_results[seed] = {
            "repairs": plausible_bugs,
            "plausible": plausible_bugs,
            "total_bugs": total_bugs,
            "repair_rate": (
                plausible_bugs / total_bugs
                if total_bugs > 0 else 0.0
            ),
            "correct_patches": pass_stats["correct_patches"],
            "total_patches": pass_stats["total_patches"],
            "pass@1": pass_stats["pass@1"],
            "pass@5": pass_stats["pass@5"],
            "pass@10": pass_stats["pass@10"],
            "pass@1_bugs": pass_stats["pass@1_bugs"],
            "pass@5_bugs": pass_stats["pass@5_bugs"],
            "pass@10_bugs": pass_stats["pass@10_bugs"],
        }

    # Aggregate across seeds
    aggregated = {}

    for metric in [
        "repair_rate",
        "pass@1",
        "pass@5",
        "pass@10",
    ]:
        values = [
            result[metric]
            for result in seed_results.values()
            if result[metric] is not None
        ]

        aggregated[metric] = np.mean(values) if values else None
        aggregated[f"{metric}_std"] = (
            np.std(values, ddof=1) if len(values) > 1 else None
        )

    aggregated["n_seeds"] = len(seed_results)
    aggregated["seed_results"] = seed_results

    for metric in ("repairs", "correct_patches", "total_patches"):
        aggregated[f"{metric}_sum"] = sum(
            result[metric] for result in seed_results.values()
        )
        for seed, result in seed_results.items():
            aggregated[f"{seed}_{metric}"] = result[metric]

    return aggregated


def merge_result_files(filepaths):
    """Merge candidate patches from files belonging to one run group."""
    merged = {}
    for filepath in filepaths:
        data = load_json_file(filepath).get("data", {})
        for bug_name, info in data.items():
            if bug_name not in merged:
                merged[bug_name] = dict(info)
                merged[bug_name]["output"] = list(info.get("output", []))
            else:
                merged[bug_name]["output"].extend(info.get("output", []))
    return merged


def process_data(data, display_name, bug_categories=None):
    stats = count_correctness(data)

    table = pd.DataFrame.from_dict(stats).transpose()
    count_cols = ["plausible", "wrong", "uncompilable", "timeout"]
    table["bug_label"] = table.apply(classify_result, axis=1)

    category_stats = None
    if bug_categories is not None:
        category_stats = defaultdict(
            lambda: {
                "plausible": 0, "total": 0, "bugs": [],
                "correct_patches": 0, "total_patches": 0
            }
        )
        
        for bug_name, row in table.iterrows():
            def normalize_key(name):
                return name.upper().replace("-", "_").replace("/", "_")

            bug_key = normalize_key(bug_name)
            category = bug_categories.get(bug_name)

            # QuixBugs and some other result files carry category metadata
            # directly in each bug entry; use it when the external mapping
            # does not contain that bug.
            if category is None:
                category = data.get(bug_name, {}).get("category", "Unknown")
            category_stats[category]["total"] += 1
            category_stats[category]["bugs"].append(bug_name)
            category_stats[category]["correct_patches"] += row["plausible"]
            category_stats[category]["total_patches"] += row["total_patches"]
            if row["bug_label"] == "plausible":
                category_stats[category]["plausible"] += 1

        for cat in category_stats:
            s = category_stats[cat]
            s["repair_rate"] = (
                s["plausible"] / s["total"] if s["total"] > 0 else 0.0
            )

    pass_stats = calculate_pass_at_k(data)
    return display_name, table, count_cols, category_stats, pass_stats


def process_file(filepath, bug_categories=None):
    data = load_json_file(filepath)["data"]
    return process_data(data, os.path.basename(filepath), bug_categories)


def _format_metric(value):
    return "" if value is None else round(value, 3)


def _fmt3(value):
    """print 用；pass@k 在样本不够、std 在只有 1 个 seed 时是 None。"""
    return "-" if value is None else f"{value:.3f}"


def append_result_csv(model, dataset, shot, config, seed_agg):
    csv_path = os.path.expanduser("~/peft4apr/results.csv")

    row = {
        "model": model,
        "dataset": dataset,
        "shot": shot,
        "config": config,
        "n_seeds": seed_agg.get("n_seeds", 0),
        "repair_sum": seed_agg.get("repairs_sum", 0),
        "correct_patches_sum": seed_agg.get("correct_patches_sum", 0),
        "total_patches_sum": seed_agg.get("total_patches_sum", 0),
        "seed_42_repairs": seed_agg.get("seed_42_repairs", 0),
        "seed_123_repairs": seed_agg.get("seed_123_repairs", 0),
        "seed_2026_repairs": seed_agg.get("seed_2026_repairs", 0),
        "seed_42_correct_patches": seed_agg.get("seed_42_correct_patches", 0),
        "seed_123_correct_patches": seed_agg.get("seed_123_correct_patches", 0),
        "seed_2026_correct_patches": seed_agg.get("seed_2026_correct_patches", 0),
        "seed_42_total_patches": seed_agg.get("seed_42_total_patches", 0),
        "seed_123_total_patches": seed_agg.get("seed_123_total_patches", 0),
        "seed_2026_total_patches": seed_agg.get("seed_2026_total_patches", 0),

        "repair_rate_mean": _format_metric(seed_agg.get("repair_rate")),
        "repair_rate_std": _format_metric(seed_agg.get("repair_rate_std")),

        "pass@1_mean": _format_metric(seed_agg.get("pass@1")),
        "pass@1_std": _format_metric(seed_agg.get("pass@1_std")),

        "pass@5_mean": _format_metric(seed_agg.get("pass@5")),
        "pass@5_std": _format_metric(seed_agg.get("pass@5_std")),

        "pass@10_mean": _format_metric(seed_agg.get("pass@10")),
        "pass@10_std": _format_metric(seed_agg.get("pass@10_std")),
    }

    rows = []

    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    updated = False

    for r in rows:
        if (
            r["model"] == model
            and r["dataset"] == dataset
            and r["shot"] == shot
            and r["config"] == config
        ):
            r.update({k: str(v) for k, v in row.items()})
            updated = True
            break

    if not updated:
        rows.append(row)

    fieldnames = list(row.keys())
    for existing_row in rows:
        for key in existing_row:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
         
def append_category_csv(model, dataset, shot, config, category_stats,
                        category_seed_stats=None):
    csv_path = os.path.expanduser(f"{PROJECT_ROOT}/results_by_category.csv")
    CATEGORIES = [
        "Expression Bug", "Control Flow Bug",
        "Reference Bug", "Statement Bug"
    ]
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    for category in CATEGORIES:
        stats = category_stats.get(category, {})
        row = {
            "model": model, "dataset": dataset,
            "shot": shot, "config": config,
            "category": category,
            "plausible": stats.get("plausible", 0),
            "total": stats.get("total", 0),
            "repair_rate": round(stats.get("repair_rate", 0.0), 3)
        }
        if category_seed_stats is not None:
            repair_sum = 0
            correct_sum = 0
            total_sum = 0
            for seed in ("seed_42", "seed_123", "seed_2026"):
                seed_stats = category_seed_stats.get(seed, {}).get(category, {})
                repairs = seed_stats.get("plausible", 0)
                correct = seed_stats.get("correct_patches", 0)
                total = seed_stats.get("total_patches", 0)
                row[f"{seed}_repairs"] = repairs
                row[f"{seed}_correct_patches"] = correct
                row[f"{seed}_total_patches"] = total
                repair_sum += repairs
                correct_sum += correct
                total_sum += total
            row["repair_sum"] = repair_sum
            row["correct_patches_sum"] = correct_sum
            row["total_patches_sum"] = total_sum
        updated = False
        for r in rows:
            if (r["model"] == model and r["dataset"] == dataset
                    and r["shot"] == shot and r["config"] == config
                    and r["category"] == category):
                r.update({k: str(v) for k, v in row.items()})
                updated = True
                break
        if not updated:
            rows.append(row)

    fieldnames = [
        "model", "dataset", "shot", "config", "category",
        "plausible", "total", "repair_rate",
        "seed_42_repairs", "seed_123_repairs", "seed_2026_repairs",
        "repair_sum",
        "seed_42_correct_patches", "seed_123_correct_patches",
        "seed_2026_correct_patches", "correct_patches_sum",
        "seed_42_total_patches", "seed_123_total_patches",
        "seed_2026_total_patches", "total_patches_sum",
    ]
    for existing_row in rows:
        for key in existing_row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
         
def main():
    parser = argparse.ArgumentParser(
        description="Summarize APR patch results."
    )

    parser.add_argument(
        "results_dir",
        help="Path to validation results dir"
    )

    parser.add_argument(
        "benchmark_name",
        help="Name of the benchmark"
    )

    parser.add_argument(
        "model_name",
        help="Name of the model"
    )

    parser.add_argument(
        "category_file",
        help="Path to bug classification JSON"
    )

    parser.add_argument(
        "--config",
        choices=("c1", "c2", "all"),
        default="all",
        help="Only analyze one configuration"
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Load bug categories
    # ---------------------------------------------------------

    bug_categories = None

    if os.path.exists(args.category_file):
        bug_categories = load_bug_categories(args.category_file)
        print(
            f"Loaded bug categories from "
            f"{args.category_file}"
        )
    else:
        print(
            "No category file found, "
            "skipping category analysis"
        )

    # ---------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------

    def get_strategy(name):
        name = name.lower()

        if "cot" in name:
            return "cot"

        if "rag" in name:
            return "rag"

        if "few" in name:
            return "few-shot"

        return "zero-shot"

    def get_config(filepath):
        name = os.path.basename(filepath).lower()

        if "_c1" in name or "c1_" in name:
            return "c1"

        if "_c2" in name or "c2_" in name:
            return "c2"

        return "default"

    # ---------------------------------------------------------
    # Discover files
    # ---------------------------------------------------------

    files = discover_result_files(args.results_dir)

    if not files:
        parser.error(
            f"No validation JSON files found "
            f"in {args.results_dir}"
        )

    groups = defaultdict(list)

    for filepath in files:
        name = os.path.basename(filepath)

        strategy = get_strategy(name)
        config = get_config(filepath)

        if args.config != "all" and config != args.config:
            continue

        groups[(strategy, config)].append(filepath)

    if not groups:
        parser.error(
            f"No matching validation JSON files found "
            f"for config={args.config}"
        )

    # ---------------------------------------------------------
    # Analyze each strategy/configuration
    # ---------------------------------------------------------

    summary_rows = []

    for (strategy, config), group_files in sorted(groups.items()):

        # IMPORTANT:
        # aggregate each seed independently, then compute
        # mean ± sample SD across seeds.
        seed_agg = aggregate_seed_results(group_files)

        print(f"\n=== {strategy}/{config} ===")

        # -----------------------------------------------------
        # Per-seed results
        # -----------------------------------------------------

        for seed, result in seed_agg["seed_results"].items():
            print(
                f"  {seed}: "
                f"Repairs={result['plausible']}/{result['total_bugs']}, " 
                f"Repair Rate={result['repair_rate']:.3f}, "
                f"pass@1={result['pass@1']:.3f}, "
                f"pass@5={result['pass@5']:.3f}, "
                f"pass@10={result['pass@10']:.3f}"
            )

        # -----------------------------------------------------
        # Mean ± SD
        # -----------------------------------------------------

        print(
            f"  Mean ± SD: "
            f"Repair Rate="
            f"{_fmt3(seed_agg['repair_rate'])} "
            f"± "
            f"{_fmt3(seed_agg['repair_rate_std'])}, "
            f"pass@1="
            f"{_fmt3(seed_agg['pass@1'])} "
            f"± "
            f"{_fmt3(seed_agg['pass@1_std'])}, "
            f"pass@5="
            f"{_fmt3(seed_agg['pass@5'])} "
            f"± "
            f"{_fmt3(seed_agg['pass@5_std'])}, "
            f"pass@10="
            f"{_fmt3(seed_agg['pass@10'])} "
            f"± "
            f"{_fmt3(seed_agg['pass@10_std'])}"
        )

        # -----------------------------------------------------
        # Save aggregated result
        # -----------------------------------------------------

        append_result_csv(
            args.model_name,
            args.benchmark_name,
            strategy,
            config,
            seed_agg
        )


        if bug_categories is not None:

            category_seed_stats = {}

            seed_groups = group_files_by_seed(group_files)

            for seed, seed_files in seed_groups.items():

                seed_data = merge_result_files(seed_files)

                _, table, _, category_stats, _ = process_data(
                    seed_data,
                    seed,
                    bug_categories
                )

                category_seed_stats[seed] = category_stats

            _, _, _, merged_category_stats, _ = process_data(
                merge_result_files(group_files),
                f"{strategy}/{config}",
                bug_categories
            )
            append_category_csv(
                args.model_name,
                args.benchmark_name,
                strategy,
                config,
                merged_category_stats,
                category_seed_stats
            )

            print(
                f"\n=== Category Analysis: "
                f"{strategy}/{config} ==="
            )

            categories = [
                "Expression Bug",
                "Control Flow Bug",
                "Reference Bug",
                "Statement Bug"
            ]

            for category in categories:

                rates = []

                for seed, stats in category_seed_stats.items():

                    s = stats.get(category, {})

                    total = s.get("total", 0)
                    plausible = s.get("plausible", 0)

                    if total > 0:
                        rates.append(plausible / total)

                if rates:

                    mean_rate = np.mean(rates)

                    std_rate = (
                        np.std(rates, ddof=1)
                        if len(rates) > 1
                        else None
                    )

                    if std_rate is not None:
                        print(
                            f"  {category:<22} "
                            f"{mean_rate:.1%} ± "
                            f"{std_rate:.1%}"
                        )
                    else:
                        print(
                            f"  {category:<22} "
                            f"{mean_rate:.1%}"
                        )

        # -----------------------------------------------------
        # Row for final console table
        # -----------------------------------------------------

        summary_rows.append({
            "strategy": strategy,
            "config": config,
            "repair_rate": seed_agg["repair_rate"],
            "repair_rate_std": seed_agg["repair_rate_std"],
            "pass@1": seed_agg["pass@1"],
            "pass@1_std": seed_agg["pass@1_std"],
            "pass@5": seed_agg["pass@5"],
            "pass@5_std": seed_agg["pass@5_std"],
            "pass@10": seed_agg["pass@10"],
            "pass@10_std": seed_agg["pass@10_std"],
            "n_seeds": seed_agg["n_seeds"],
        })

    # ---------------------------------------------------------
    # Final summary table
    # ---------------------------------------------------------

    df = pd.DataFrame(summary_rows)

    print("\n=== Summary ===")
    print(df.to_string(index=False))

    print("\n=== LaTeX ===")

    latex_df = df.copy()

    latex_df["Repair Rate"] = latex_df.apply(
        lambda r:
            f"{r['repair_rate']:.3f} "
            f"± {r['repair_rate_std']:.3f}",
        axis=1
    )

    latex_df["pass@1"] = latex_df.apply(
        lambda r:
            f"{r['pass@1']:.3f} "
            f"± {r['pass@1_std']:.3f}",
        axis=1
    )

    latex_df["pass@5"] = latex_df.apply(
        lambda r:
            f"{r['pass@5']:.3f} "
            f"± {r['pass@5_std']:.3f}",
        axis=1
    )

    latex_df["pass@10"] = latex_df.apply(
        lambda r:
            f"{r['pass@10']:.3f} "
            f"± {r['pass@10_std']:.3f}",
        axis=1
    )

    latex_df = latex_df[
        [
            "strategy",
            "config",
            "Repair Rate",
            "pass@1",
            "pass@5",
            "pass@10",
            "n_seeds",
        ]
    ]

    print(
        latex_df.to_latex(
            index=False,
            escape=False,
            caption=(
                f"APR results of "
                f"{args.model_name} on "
                f"{args.benchmark_name}"
            ),
            column_format="llccccr",
            position="htbp",
        )
    )

if __name__ == "__main__":
    main()
