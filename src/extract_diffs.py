"""
extract_diffs.py
对比模型输出 (output_cleaned.json) 与真实补丁 (ThinkRepair Datasets)，
提取每个模型输出与 ground truth fix 之间的 unified diff。
用法:
    python extract_diffs.py path/to/output_cleaned.json
    python extract_diffs.py path/to/output_cleaned.json --judge   # 追加付费的 fault-type judge
输出:
    同目录下生成 *_with_diffs.json，包含每个输出的 diff 信息
"""

import argparse
import copy
import difflib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional
import javalang

import patch_fixes
from bug_classification import classify_bug

DIFF_ANALYSIS_SCHEMA_VERSION = 10
NORMALIZER_VERSION = "java_tokens_v3"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GT_DIR = PROJECT_ROOT / "src" / "ThinkRepair-main" / "Datasets"
GT_FILES = {
    "quixbugs": os.path.join(GT_DIR, "quixbugs.json"),
    "humaneval": os.path.join(GT_DIR, "humaneval.json"),
    "defects4j": os.path.join(GT_DIR, "defects4j_merged.json"),
}
# A fix taken from GT_FILES, or one rebuilt from the real Defects4J patch when
# GT_FILES has no entry for the bug (see patch_fixes).  Recorded per entry so a
# reader can tell the two apart without re-deriving which keys were missing.
FIX_SOURCE_BENCHMARK = "benchmark_fix"
FIX_SOURCE_PATCH = "d4j_patch"

# The evaluated benchmarks carry the stored fault-type labels.  Their keys are
# the cleaned-output keys verbatim (defects4j: 217/217), so the label lookup is
# a plain dict hit -- unlike the *fix*, which still comes from GT_FILES and, for
# defects4j, needs map_key_to_gt.
BENCH_DIR = PROJECT_ROOT / "datasets" / "benchmarks"
BENCH_FILES = {
    "quixbugs": os.path.join(BENCH_DIR, "quixbugs-java_c1.json"),
    "humaneval": os.path.join(BENCH_DIR, "humaneval_c1.json"),
    "defects4j": os.path.join(BENCH_DIR, "defects4j_c1.json"),
}

CATEGORY_UNKNOWN = "Unknown"

STRATEGIES = ("zero-shot", "few-shot", "cot", "rag")
RUN_POLICY_PREFIX = "seed"


def in_run_scope(filepath, root_dir, strategies=STRATEGIES,
                 policy_prefix=RUN_POLICY_PREFIX):
    """True when ``filepath`` is a run this metric covers.  See STRATEGIES above."""
    parts = os.path.relpath(str(filepath), root_dir).split(os.sep)
    if len(parts) < 5:
        return False
    if strategies and parts[2] not in strategies:
        return False
    if policy_prefix and not parts[3].startswith(policy_prefix):
        return False
    return True


def map_key_to_gt(key, benchmark):
    """将 cleaned output 的 key 映射为 ground truth 的 key。
    Defects4J: Chart_1_/path/... -> Chart-1
    其他: 直接匹配
    """
    if benchmark == "defects4j":
        # 提取开头的 Chart_N 或 Lang_N 或 Math_N 等
        m = re.match(r"^(\w+)[-_](\d+)", key)
        if m:
            return f"{m.group(1)}-{m.group(2)}"
    return key


def detect_benchmark(filepath):
    """从文件路径检测 benchmark 类型"""
    basename = os.path.basename(filepath).lower()
    dirname = os.path.dirname(filepath).lower()
    full = (dirname + "/" + basename).lower()

    if "defects4j" in full or "d4j" in full:
        return "defects4j"
    elif "humaneval" in full:
        return "humaneval"
    elif "quixbugs" in full:
        return "quixbugs"
    return None


def load_ground_truth(benchmark):
    """加载真实补丁"""
    if benchmark not in GT_FILES:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    path = GT_FILES[benchmark]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Ground truth not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


def load_benchmark_entries(benchmark):
    """The evaluated benchmark's own entries, keyed by the cleaned-output key.

    ``load_benchmark_categories`` reads the labels out of this; the defects4j
    patch fallback also needs each entry's ``function range`` to know which
    hunks of the patch belong to the snippet it was asked to fix.
    """
    path = BENCH_FILES.get(benchmark)
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        payload = json.load(f)
    return payload.get("data", payload) or {}


def load_benchmark_categories(benchmark):
    """Load stored fault-type labels, keyed by the cleaned-output key.

    Returns ``{key: category_name}``.  A missing file or an ``Unknown`` label
    simply leaves that bug without ground-truth fault-type evidence, which the
    downstream match logic reports as ``None`` rather than as a mismatch --
    absence of a label is not evidence about the patch.
    """
    categories = {}
    for key, entry in load_benchmark_entries(benchmark).items():
        category = (entry or {}).get("category")
        if category and category != CATEGORY_UNKNOWN:
            categories[key] = category
    return categories

def compute_diff(generated: str, ground_truth: str, *, normalized_equal: bool):
    """只提取差异行（不包含上下文），忽略缩进差异。

    空白归一化后再比较（不含 AST）。``normalized_equal`` 是调用方已经算好的同一
    对字符串的比较结果，直接传进来可以省掉这里重复跑一遍分词器。
    """
    if normalized_equal:
        return ""
    gen_lines = [line + "\n" for line in _normalize_diff_lines(generated)]
    gt_lines = [line + "\n" for line in _normalize_diff_lines(ground_truth)]

    # n=0 消除上下文，只保留差异块
    diff_lines = list(
        difflib.unified_diff(
            gen_lines, gt_lines,
            fromfile="model_output",
            tofile="ground_truth",
            n=0,
        )
    )
    return "".join(diff_lines) if diff_lines else ""


def strip_java_comments(code: str):
    """Remove Java comments without touching string or character literals."""
    result = []
    i = 0
    state = "code"
    while i < len(code):
        ch = code[i]
        nxt = code[i + 1] if i + 1 < len(code) else ""
        if state == "code":
            if ch == '"':
                state = "string"
            elif ch == "'":
                state = "char"
            elif ch == "/" and nxt == "/":
                state = "line_comment"
                result.extend((" ", " "))
                i += 2
                continue
            elif ch == "/" and nxt == "*":
                state = "block_comment"
                result.extend((" ", " "))
                i += 2
                continue
            result.append(ch)
        elif state in ("string", "char"):
            result.append(ch)
            if ch == "\\" and i + 1 < len(code):
                result.append(code[i + 1])
                i += 1
            elif (state == "string" and ch == '"') or (state == "char" and ch == "'"):
                state = "code"
        elif state == "line_comment":
            if ch == "\n":
                result.append(ch)
                state = "code"
        else:
            if ch == "*" and nxt == "/":
                result.extend((" ", " "))
                i += 2
                state = "code"
            elif ch == "\n":
                result.append(ch)
        i += 1
    return "".join(result)


def normalize_whitespace(code: str):
    """去掉注释，并忽略不影响 Java token 的空白差异。"""
    code = strip_java_comments(code)
    try:
        tokens = list(javalang.tokenizer.tokenize(code))
        return " ".join(token.value for token in tokens)
    except (javalang.tokenizer.LexerError, TypeError):
        return " ".join(code.split())


def _normalize_diff_lines(code: str):
    """Normalize tokens within each source line while retaining line structure."""
    lines = []
    for line in strip_java_comments(code).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            normalized = " ".join(
                token.value for token in javalang.tokenizer.tokenize(stripped)
            )
        except (javalang.tokenizer.LexerError, TypeError):
            normalized = " ".join(stripped.split())
        if normalized:
            lines.append(normalized)
    return lines


def is_python_code(code):
    code = code.strip()
    if re.search(r'^\s*def\s+\w+\s*\(', code, re.M):
        return True
    if re.search(r'^\s*import\s+\w+', code, re.M):
        return True
    if re.search(r'\belif\b', code):
        return True
    return False


def is_no_op(analysis) -> bool:
    """True when the patch leaves the buggy source untouched.

    Read off the analysis rather than the raw output so it stays true for a
    deduplicated record, where one analysis stands for several outputs.
    """
    return not analysis.get("model_minus") and not analysis.get("model_plus")


def analyze_candidate(buggy: str, model_output: str, gt_fix: str,
                      gt_fault_type=None,
                      fault_type_source: Optional[str] = None,
                      gt_diff=None,
                      bug_name=""):
    """Per-output analysis: location, fault type, and exact-patch reproduction."""

    exact_match = (
        normalize_whitespace(model_output)
        == normalize_whitespace(gt_fix)
    )

    model_minus, model_plus, _ = normalized_text_diff(
        buggy, model_output
    )
    is_noop = not model_minus and not model_plus

    model_fault_type = None
    model_fault_reason = None

    if exact_match:
        model_fault_reason = "exact_match_excluded"
    elif is_noop:
        model_fault_reason = "no_op"
    elif is_python_code(model_output):
        model_fault_reason = "python_code"
    elif not model_output.strip():
        model_fault_reason = "empty_output"
    else:
        try:
            result = classify_bug(
                buggy_code=buggy,
                fixed_code=model_output,
                bug_name=bug_name,
            )

            if "error" not in result:
                model_fault_type = result.get("category_name")
                model_fault_reason = result.get("reason")
            else:
                model_fault_reason = result.get("error")

        except Exception as e:
            model_fault_reason = f"classification_error: {e}"

    analysis = classify_patch(
        buggy,
        model_output,
        gt_fix,
        gt_fault_type=gt_fault_type,
        model_fault_type=model_fault_type,
        fault_type_source=fault_type_source,
        gt_diff=(
            gt_diff
            if gt_diff is not None
            else normalized_text_diff(buggy, gt_fix)
        ),
    )

    analysis["exact_match"] = exact_match
    analysis["model_fault_type_reason"] = model_fault_reason
    if exact_match:
        analysis["location_match_type"] = "exact"
        analysis["location_intersection"] = sorted(set(analysis["gt_changed_lines"]))
        analysis["location_intersection_size"] = len(analysis["gt_changed_lines"])
        analysis["location_union_size"] = len(analysis["gt_changed_lines"])
        analysis["location_coverage"] = 1.0
        analysis["fault_type_match"] = True

    return analysis


# ============================================================
# 第三步: 补丁归因分析 — 对比 buggy->gt_fix 与 buggy->model_output 的 diff
# ============================================================
def normalized_text_diff(buggy: str, patch: str):
    """计算 buggy->patch 的语义 diff，提取行号 + 内容"""
    buggy_norm = _normalize_diff_lines(buggy)
    patch_norm = _normalize_diff_lines(patch)

    for lines in [buggy_norm, patch_norm]:
        if lines and lines[-1] != "":
            lines.append("")

    diff_lines = list(difflib.unified_diff(buggy_norm, patch_norm, fromfile="buggy", tofile="patch", n=0,))

    minus_lines = []
    plus_lines = []
    changed_line_nums = set()
    current_old = 0
    current_new = 0

    in_hunk = False
    for line in diff_lines:
        if line.startswith("---") or line.startswith("+++"):
            continue
        if line.startswith("@@"):
            in_hunk = True
            m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if m:
                current_old = int(m.group(1))
                current_new = int(m.group(2))
        elif in_hunk and line.startswith("-"):
            minus_lines.append(line[1:])
            changed_line_nums.add(current_old)
            current_old += 1
        elif in_hunk and line.startswith("+"):
            plus_lines.append(line[1:])
            changed_line_nums.add(current_old)
            current_new += 1
        elif in_hunk:
            current_old += 1
            current_new += 1

    return minus_lines, plus_lines, changed_line_nums


def classify_location(model_lines, gt_lines):
    """Classify model locations against ground-truth locations.

    ``location_coverage`` is the Jaccard index ``|G & M| / |G | M|``: it falls
    when the model misses ground-truth lines *and* when it touches lines the
    ground truth never changed, so an over-eager patch cannot score full marks
    by covering everything.  It is undefined when both sides are empty -- the
    union is the denominator -- and the explicit ``None`` keeps that distinct
    from a real zero-coverage patch.
    """
    model_set = set(model_lines)
    gt_set = set(gt_lines)
    intersection = model_set & gt_set
    union = model_set | gt_set
    if model_set == gt_set:
        match_type = "exact"
    elif intersection:
        match_type = "partial"
    else:
        match_type = "mismatch"

    return {
        "location_match_type": match_type,
        "location_intersection": sorted(intersection),
        "location_intersection_size": len(intersection),
        "location_union_size": len(union),
        "location_coverage": len(intersection) / len(union) if union else None,
    }


def classify_fault_type(gt_type, model_type):
    """Compare two single-label fault types."""
    if gt_type is None or model_type is None:
        return None
    return gt_type == model_type


def classify_patch(buggy: str, model_output: str, gt_fix: str,
                   gt_fault_type=None, model_fault_type=None,
                   fault_type_source: Optional[str] = None, *, gt_diff):
    """Compare the normalized diffs from buggy code to both patches.
    The ground-truth fault type comes directly from the benchmark label.
    The model patch fault type is classified by bug_classification.py.
    """
    gt_minus, gt_plus, gt_lines = gt_diff
    model_minus, model_plus, model_lines = normalized_text_diff(buggy, model_output)
    location = classify_location(model_lines, gt_lines)
    fault_type_match = classify_fault_type(gt_fault_type, model_fault_type)

    return {
        **location,
        "fault_type_match": fault_type_match,
        "gt_changed_lines": sorted(set(gt_lines)),
        "model_changed_lines": sorted(set(model_lines)),
        "gt_minus": gt_minus,
        "gt_plus": gt_plus,
        "model_minus": model_minus,
        "model_plus": model_plus,
        "gt_fault_type": gt_fault_type,
        "model_fault_type": model_fault_type,
    }


def _load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def _extract_diffs(cleaned_path: str, verbose=False):
    benchmark = detect_benchmark(cleaned_path)
    if benchmark is None:
        raise ValueError(f"Cannot detect benchmark type from path: {cleaned_path}")
    if verbose:
        print(f"Benchmark: {benchmark}")
        print(f"Cleaned output: {cleaned_path}")

    gt_data = load_ground_truth(benchmark)
    bench_entries = load_benchmark_entries(benchmark)
    gt_categories = load_benchmark_categories(benchmark)
    model_data = _load_json(cleaned_path)
    if "data" not in model_data:
        raise ValueError("No 'data' key in model output JSON")

    valid_path = cleaned_path.replace("_output_cleaned.json", "_valid.json")
    valid_data = _load_json(valid_path) if os.path.exists(valid_path) else None
    result = copy.deepcopy(model_data)
    result["diff_analysis_schema_version"] = DIFF_ANALYSIS_SCHEMA_VERSION
    result["normalizer_version"] = NORMALIZER_VERSION

    stats = {
        "total_entries": 0,
        "total_outputs": 0,
        "changed_outputs": 0,
        "exact_matches": 0,
        "location_exact": 0,
        "location_partial": 0,
        "location_mismatch": 0,
        "location_unavailable": 0,
        "fault_type_matches": 0,
        "fault_type_mismatches": 0,
        "fault_type_unavailable": 0,
    }

    for key, entry in result["data"].items():
        gt_entry = gt_data.get(map_key_to_gt(key, benchmark)) or {}
        # "" is a real fix (Closure-46's whole span is deleted); None is a missing one.
        gt_fix = gt_entry.get("fix")
        if gt_fix is None:
            gt_fix = patch_fixes.recover_fix(
                key, (bench_entries.get(key) or {}).get("function range"),
                buggy=entry.get("input"))
        if gt_fix is None:
            entry["analysis_skipped"] = "no_ground_truth_fix"
            if verbose:
                print(f"  SKIPPED: no ground-truth fix for '{key}'")
            continue

        # The fault-type label is keyed verbatim by the cleaned-output key, not
        # by the mapped ground-truth key -- the two key spaces differ only for
        # defects4j, where the label file already uses the evaluated keys.
        gt_fault_type = gt_categories.get(key)
        fault_type_source = "benchmark_label" if gt_fault_type else None
        buggy = entry.get("input", "") or gt_entry.get("buggy", "")
        outputs = entry.get("output", [])
        valid_parts = valid_data.get("data", {}).get(key, {}).get("output", []) if valid_data else []
        stats["total_entries"] += 1
        entry.update({
            "diffs": [],
            "patch_analysis": [],
        })
        # Depends only on the bug and its ground-truth fix, so it is the same for
        # every output below and is computed once here instead of once per output.
        gt_diff = normalized_text_diff(buggy, gt_fix)
        exact_cnt = 0
        entry_location_counts = {
            "exact": 0,
            "partial": 0,
            "mismatch": 0,
            "unavailable": 0,
        }
        entry_changed_outputs = 0
        patch_index = {}

        for index, output in enumerate(outputs):
            stats["total_outputs"] += 1
            validator = valid_parts[index] if index < len(valid_parts) else {}
            # One copy of the verdict, not two: the validator's own
            # correctness/failure_reason were previously written out again
            # under a validator_ prefix.  The failure_reason pair was identical
            # on all 1949 outputs; the correctness pair differed only because
            # correctness is relabelled to no_op below.
            failure_reason = validator.get("failure_reason", "")
            correctness = validator.get("correctness", "unknown")
            patch_key = (
                tuple(_normalize_diff_lines(output)),
                normalize_whitespace(output),
            )
            analysis = patch_index.get(patch_key)
            if analysis is None:
                analysis = analyze_candidate(
                    buggy,
                    output,
                    gt_fix,
                    gt_fault_type=gt_fault_type,
                    fault_type_source=fault_type_source,
                    gt_diff=gt_diff,
                    bug_name=key
                )
                analysis["outputs"] = []
                patch_index[patch_key] = analysis
                entry["patch_analysis"].append(analysis)
                # is_python_code reads the raw text, but every pattern it looks
                # for survives normalization, so it is constant within a group.
                entry["diffs"].append(
                    "[Python code - skipped]" if is_python_code(output)
                    else compute_diff(output, gt_fix,
                                      normalized_equal=analysis["exact_match"])
                )

            if is_no_op(analysis):
                # The patch leaves the buggy source untouched, so the validator's
                # verdict on it is not a verdict on a patch.  The relabel is per
                # output only because correctness is.
                correctness = "no_op"
            analysis["outputs"].append({
                "index": index,
                "correctness": correctness,
                "failure_reason": failure_reason,
            })

        # Every metric here counts outputs, not distinct patches, so the
        # per-patch numbers are weighted by how many outputs produced the patch.
        for analysis in entry["patch_analysis"]:
            weight = len(analysis["outputs"])

            if analysis["exact_match"]:
                exact_cnt += weight
                stats["exact_matches"] += weight
                
            if is_no_op(analysis):
                continue
            location_type = analysis.get("location_match_type")
            if location_type in entry_location_counts:
                entry_location_counts[location_type] += weight
                stats[f"location_{location_type}"] += weight
            else:
                entry_location_counts["unavailable"] += weight
                stats["location_unavailable"] += weight

            fault_type_match = analysis.get("fault_type_match")

            if fault_type_match is True:
                stats["fault_type_matches"] += weight
            elif fault_type_match is False:
                stats["fault_type_mismatches"] += weight
            elif not is_no_op(analysis):
                stats["fault_type_unavailable"] += weight


            stats["changed_outputs"] += weight
            entry_changed_outputs += weight


        entry["exact_match_count"] = exact_cnt
        entry["fault_type_summary"] = {
            "total_outputs": len(outputs),
            "changed_outputs": entry_changed_outputs,
            "gt_fault_type": gt_fault_type,
            "matches": (sum(
                    len(a["outputs"])
                    for a in entry["patch_analysis"]
                    if a.get("fault_type_match") is True
                )
            ),
            "mismatches": (
                sum(
                    len(a["outputs"])
                    for a in entry["patch_analysis"]
                    if a.get("fault_type_match") is False
                )
            ),
            "unavailable": (
                sum(
                    len(a["outputs"])
                    for a in entry["patch_analysis"]
                    if a.get("fault_type_match") is None
                    and not is_no_op(a)
                )
            ),
        }

    total = stats["total_outputs"]
    location_classified = (
            stats["location_exact"]
            + stats["location_partial"]
            + stats["location_mismatch"]
        )

    location_matches = (
            stats["location_exact"]
            + stats["location_partial"]
        )
    fault_type_classified = (
        stats["fault_type_matches"]
        + stats["fault_type_mismatches"]
    )
    result["diff_summary"] = {
        "schema_version": DIFF_ANALYSIS_SCHEMA_VERSION,
        "total_entries": stats["total_entries"],
        "total_outputs": total,
        "changed_outputs": stats["changed_outputs"],
        "exact_matches": stats["exact_matches"],
        "location_exact_matches": stats["location_exact"],
        "location_partial_matches": stats["location_partial"],
        "location_mismatches": stats["location_mismatch"],
        "location_unavailable": stats["location_unavailable"],
        "location_match_rate": (
            location_matches / location_classified
                if location_classified else None
            ),
        "fault_type_matches": stats["fault_type_matches"],
        "fault_type_mismatches": stats["fault_type_mismatches"],
        "fault_type_unavailable": stats["fault_type_unavailable"],
        "fault_type_match_rate": (
                stats["fault_type_matches"] / fault_type_classified
                if fault_type_classified else None
            )
        }

    out_path = cleaned_path.replace(".json", "_with_diffs.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    return out_path, benchmark, stats, result["diff_summary"]


def extract_diffs(cleaned_path: str):
    try:
        out_path, _, stats, _ = _extract_diffs(cleaned_path, verbose=True)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}")
        return None
    print(f"\nSaved: {out_path}")
    print(f"Summary: {stats['total_entries']} entries, {stats['total_outputs']} outputs")
    if stats["total_outputs"]:
        rate = stats["exact_matches"] / stats["total_outputs"] * 100
        print(f"  Exact matches: {stats['exact_matches']}/{stats['total_outputs']} ({rate:.1f}%)")
    return out_path


def extract_diffs_silent(cleaned_path):
    out_path, benchmark, stats, summary = _extract_diffs(
        cleaned_path, verbose=False
    )
    return {
        "file": cleaned_path,
        "benchmark": benchmark,
        "entries": stats["total_entries"],
        "outputs": stats["total_outputs"],
        "exact_matches": stats["exact_matches"],
        "out_path": out_path,
    }


def already_extracted(cleaned_path):
    """这个 cleaned 文件旁边已经有 _with_diffs.json 了。"""
    return os.path.exists(cleaned_path.replace(".json", "_with_diffs.json"))


def batch_extract_diffs(root_dir=None,
                        strategies=STRATEGIES, policy_prefix=RUN_POLICY_PREFIX,
                        workers=8):
    """批量处理范围内所有 *_output_cleaned.json 文件"""
    if root_dir is None:
        root_dir = PROJECT_ROOT / "datasets" / "results"
    import csv
    import threading
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    files = list(Path(root_dir).rglob("*_output_cleaned.json"))
    # 排除已含 diffs 的文件
    files = [f for f in files if "_with_diffs" not in str(f)]

    # Report what the scope filter drops rather than filtering quietly: a run
    # silently missing from the figures looks exactly like a run that scored
    # zero, and the two are indistinguishable after the fact.
    skipped = Counter()
    kept = []
    for path in files:
        parts = os.path.relpath(str(path), root_dir).split(os.sep)
        # 6 月那两轮老结果被写进了 ..._validation.log/ 目录（那目录本该只放每 bug
        # 一个的验证日志），它们和正式的 seed_42 是同一个 cell 的另一轮跑法，
        # 收进来会让那一格从 3 个样本变成 4 个。
        if any(p.endswith(".log") for p in parts):
            skipped["嵌在 .log 目录里（旧一轮的跑法）"] += 1
            continue
        if in_run_scope(path, root_dir, strategies, policy_prefix):
            kept.append(path)
            continue
        if len(parts) < 5:
            skipped["扁平结构（strategy 只在文件名里）"] += 1
        elif strategies and parts[2] not in strategies:
            skipped[f"范围外 strategy: {parts[2]}"] += 1
        else:
            skipped[f"非 seed policy: {parts[3]}"] += 1
    files = kept

    print(f"Found {len(files)} files to process  ({workers} 线程)\n")
    if skipped:
        print(f"范围过滤排除 {sum(skipped.values())} 个文件:")
        for reason, count in skipped.most_common():
            print(f"  {count:4d}  {reason}")
        print()

    print_lock = threading.Lock()

    def work(index, path):
        path = str(path)
        with print_lock:
            print(f"[{index}/{len(files)}] {path}", flush=True)
        if already_extracted(path):
            with print_lock:
                print(f"  -> 已有 diff，跳过", flush=True)
            return index, None
        try:
            summary = extract_diffs_silent(path)
        except Exception as e:
            with print_lock:
                print(f"  -> ERROR: {e}", flush=True)
            return index, {"file": path, "error": str(e)}
        rate = (summary["exact_matches"] / summary["outputs"] * 100
                if summary["outputs"] else 0.0)
        with print_lock:
            print(f"  -> {summary['outputs']} outputs, exact match: {rate:.1f}%",
                  flush=True)
        return index, summary

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda item: work(*item), enumerate(files, 1)))

    summaries = []
    errors = []
    for _, outcome in results:
        if outcome is None:
            continue
        if "error" in outcome:
            errors.append(outcome)
        else:
            summaries.append(outcome)

    # 汇总 CSV
    csv_path = os.path.join(root_dir, "..", "diff_extraction_summary.csv")
    if summaries:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
            writer.writeheader()
            writer.writerows(summaries)
        print(f"\nSummary CSV saved: {csv_path}")

    # 全局统计
    total_files = len(summaries)
    total_outs = sum(s["outputs"] for s in summaries)
    total_exact = sum(s["exact_matches"] for s in summaries)
    print(f"\n{'='*50}")
    print(f"Total: {total_files} files, {total_outs} outputs")
    print(f"Exact matches: {total_exact}/{total_outs} ({total_exact/total_outs*100:.1f}%)" if total_outs > 0 else "")
    print(f"Errors: {len(errors)}")

    return summaries



def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract auditable patch differences")
    parser.add_argument("path", nargs="?", help="*_output_cleaned.json file")
    parser.add_argument("--batch", action="store_true", help="process all result files")
    parser.add_argument("--root-dir", default=str(PROJECT_ROOT / "datasets" / "results"))
    parser.add_argument("--strategies", default=",".join(STRATEGIES),
                        help="逗号分隔；空字符串表示不过滤")
    parser.add_argument("--policy-prefix", default=RUN_POLICY_PREFIX,
                        help="run 变体目录前缀（seed）；空字符串表示不过滤")
    parser.add_argument("--workers", type=int, default=8,
                        help="--batch 的并发线程数")

    args = parser.parse_args(argv)
    if not args.batch and not args.path:
        parser.error("path is required unless --batch is used")
    return args

if __name__ == "__main__":
    args = _parse_args()
    strategies = tuple(s for s in args.strategies.split(",") if s)
    if args.batch:
        batch_extract_diffs(
            args.root_dir,
            strategies=strategies,
            policy_prefix=args.policy_prefix,
            workers=args.workers,
        )
    else:
        out_path = extract_diffs(args.path)