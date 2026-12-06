from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def safe_mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()

    root = Path(args.work_dir).resolve()
    threshold = args.threshold
    predictions = read_jsonl(root / "predictions.jsonl")
    human_nodes = read_jsonl(root / "human_nodes.jsonl")
    ai_nodes = read_jsonl(root / "ai_nodes_AL_R1.jsonl")
    manifest = json.loads((root / "selection_manifest.json").read_text(encoding="utf-8"))

    node_counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for row in human_nodes:
        node_counts[(row["paper_id"], row["node_level"], "human")] += 1
    for row in ai_nodes:
        node_counts[(row["paper_id"], row["node_level"], "ai")] += 1

    best_ai: dict[tuple[str, str, str], dict] = {}
    for row in predictions:
        key = (row["paper_id"], row["node_level"], row["generated_node_id"])
        if key not in best_ai or row["probability"] > best_ai[key]["probability"]:
            best_ai[key] = row

    covered_human: set[tuple[str, str, str]] = set()
    for row in best_ai.values():
        if row["probability"] >= threshold:
            covered_human.add((row["paper_id"], row["node_level"], row["human_node_id"]))

    rows: list[dict] = []
    for paper in manifest["paper_ids"]:
        selected = next(item for item in manifest["selections"] if item["paper_id"] == paper)
        paper_best = [row for key, row in best_ai.items() if key[0] == paper]
        for level in ("B", "C", "ALL"):
            scoped = paper_best if level == "ALL" else [row for row in paper_best if row["node_level"] == level]
            human_count = sum(
                node_counts[(paper, item_level, "human")]
                for item_level in (("B", "C") if level == "ALL" else (level,))
            )
            ai_count = len(scoped)
            matched = [row for row in scoped if row["probability"] >= threshold]
            covered_count = sum(
                1
                for item in covered_human
                if item[0] == paper and (level == "ALL" or item[1] == level)
            )
            probabilities = [float(row["probability"]) for row in scoped]
            rows.append(
                {
                    "paper_id": paper,
                    "model": selected["model"],
                    "group": "AL_R1",
                    "level": level,
                    "human_nodes": human_count,
                    "ai_nodes": ai_count,
                    "ai_to_human_node_ratio": ai_count / human_count if human_count else None,
                    "matched_ai_nodes": len(matched),
                    "unmatched_ai_nodes": ai_count - len(matched),
                    "ai_match_coverage": len(matched) / ai_count if ai_count else None,
                    "covered_human_nodes": covered_count,
                    "human_reference_coverage": covered_count / human_count if human_count else None,
                    "mean_best_probability": safe_mean(probabilities),
                    "median_best_probability": statistics.median(probabilities) if probabilities else None,
                }
            )

    fieldnames = list(rows[0])
    with (root / "per_paper_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    overall_rows = []
    for level in ("B", "C", "ALL"):
        subset = [row for row in rows if row["level"] == level]
        human_count = sum(row["human_nodes"] for row in subset)
        ai_count = sum(row["ai_nodes"] for row in subset)
        matched = sum(row["matched_ai_nodes"] for row in subset)
        covered = sum(row["covered_human_nodes"] for row in subset)
        weighted_probability = sum(
            row["mean_best_probability"] * row["ai_nodes"]
            for row in subset
            if row["mean_best_probability"] is not None
        )
        overall_rows.append(
            {
                "level": level,
                "papers": len(subset),
                "human_nodes": human_count,
                "ai_nodes": ai_count,
                "ai_to_human_node_ratio": ai_count / human_count if human_count else None,
                "matched_ai_nodes": matched,
                "unmatched_ai_nodes": ai_count - matched,
                "ai_match_coverage": matched / ai_count if ai_count else None,
                "covered_human_nodes": covered,
                "human_reference_coverage": covered / human_count if human_count else None,
                "mean_best_probability": weighted_probability / ai_count if ai_count else None,
            }
        )

    summary = {
        "scope": manifest["scope"],
        "selection_rule": manifest["selection_rule"],
        "threshold": threshold,
        "probability_rule": "mean of forward and reversed claim-pair probabilities",
        "candidate_pairs": len(predictions),
        "overall": overall_rows,
        "limitations": [
            "This is a deterministic one-group-per-paper sample, not the full 600-run analysis.",
            "A papers use deepseek-flash and C papers use deepseek-pro; topic and model effects are confounded.",
            "No new pairwise human labels were supplied, so these are alignment/coverage statistics rather than precision, recall, or F1.",
            "A threshold match means semantic equivalence according to the frozen reranker, not verified historical correctness.",
        ],
    }
    (root / "comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    all_row = next(row for row in overall_rows if row["level"] == "ALL")
    report = f"""# AI 结果与人类基线抽样比较

日期：2026-11-11

## 范围与选择规则

- 参照：20 篇审核后人类论证树（A01–A10、C01–C10）。
- AI：每篇只选 `AL_R1` 一组；A 组为 `deepseek-flash`，C 组为 `deepseek-pro`。
- 未运行其余 580 个生成版本。
- 只比较同篇、同层级的 B–B 与 C–C 节点。
- 匹配概率为正反输入顺序概率的平均值，阈值固定为 `{threshold:.9f}`。

## 总体结果

| 层级 | 人类节点 | AI 节点 | AI/人类节点比 | 匹配 AI 节点 | AI 匹配覆盖率 | 被覆盖人类节点 | 人类参照覆盖率 | 平均最佳概率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for row in overall_rows:
        report += (
            f"| {row['level']} | {row['human_nodes']} | {row['ai_nodes']} | "
            f"{row['ai_to_human_node_ratio']:.3f} | {row['matched_ai_nodes']} | "
            f"{row['ai_match_coverage']:.3f} | {row['covered_human_nodes']} | "
            f"{row['human_reference_coverage']:.3f} | {row['mean_best_probability']:.3f} |\n"
        )
    report += f"""

总体上，{all_row['ai_nodes']} 个 AI B/C 节点中有 {all_row['matched_ai_nodes']} 个达到匹配阈值，AI 节点匹配覆盖率为 {all_row['ai_match_coverage']:.1%}；{all_row['human_nodes']} 个人类参照节点中有 {all_row['covered_human_nodes']} 个至少被一个 AI 节点覆盖，人类参照覆盖率为 {all_row['human_reference_coverage']:.1%}。

## 文件

- `per_paper_comparison.csv`：逐篇、逐层级明细。
- `comparison_summary.json`：机器可读汇总。
- `predictions.jsonl`：全部候选对及正反向概率。
- `mapping/`：阈值标签、最佳匹配和未匹配节点。
- `selection_manifest.json`：20 个被选版本及源文件哈希。

## 解释边界

本结果衡量 AI 论证树相对人类参照树的语义对齐与覆盖程度，不等同于论文事实正确性、引文准确性或人工评分。由于本轮没有新增逐对人工标签，不能从这些结果计算 Precision、Recall 或 F1。A/C 组同时混合主题差异与模型差异，也不能据此单独识别模型效应。
"""
    (root / "AI_vs_HUMAN_REPORT_20261111.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
