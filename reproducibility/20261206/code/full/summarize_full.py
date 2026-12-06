from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[tuple(row[key] for key in keys)].append(row)
    result = []
    for identity, subset in sorted(buckets.items()):
        human = sum(row["human_nodes"] for row in subset)
        ai = sum(row["ai_nodes"] for row in subset)
        matched = sum(row["matched_ai_nodes"] for row in subset)
        covered = sum(row["covered_human_nodes"] for row in subset)
        item = {key: value for key, value in zip(keys, identity)}
        item.update(
            {
                "runs": len(subset),
                "candidate_pairs": sum(row["candidate_pairs"] for row in subset),
                "human_node_opportunities": human,
                "ai_nodes": ai,
                "ai_to_human_node_ratio": ai / human if human else None,
                "matched_ai_nodes": matched,
                "ai_match_coverage": matched / ai if ai else None,
                "covered_human_node_opportunities": covered,
                "human_reference_coverage": covered / human if human else None,
                "mean_run_ai_match_coverage": statistics.fmean(
                    row["ai_match_coverage"] for row in subset if row["ai_match_coverage"] is not None
                ),
                "mean_run_human_reference_coverage": statistics.fmean(
                    row["human_reference_coverage"]
                    for row in subset
                    if row["human_reference_coverage"] is not None
                ),
            }
        )
        result.append(item)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()
    root = Path(args.work_dir).resolve()
    threshold = args.threshold
    manifest = json.loads((root / "full_selection_manifest.json").read_text(encoding="utf-8"))

    best_ai: dict[tuple[str, str, str], dict] = {}
    candidate_counts: Counter = Counter()
    for row in read_jsonl(root / "predictions.jsonl"):
        run_id = row["run_id"]
        level = row["node_level"]
        candidate_counts[(run_id, level)] += 1
        key = (run_id, level, row["generated_node_id"])
        if key not in best_ai or float(row["probability"]) > float(best_ai[key]["probability"]):
            best_ai[key] = row

    human_counts = Counter(
        (row["paper_id"], row["node_level"]) for row in read_jsonl(root / "human_nodes.jsonl")
    )
    ai_counts = Counter((row["run_id"], row["node_level"]) for row in read_jsonl(root / "ai_nodes_full.jsonl"))

    per_run: list[dict] = []
    for run in manifest["runs_detail"]:
        for level in ("B", "C", "ALL"):
            levels = ("B", "C") if level == "ALL" else (level,)
            scoped = [
                row
                for (rid, item_level, _), row in best_ai.items()
                if rid == run["run_id"] and item_level in levels
            ]
            human_count = sum(human_counts[(run["paper"], item_level)] for item_level in levels)
            ai_count = sum(ai_counts[(run["run_id"], item_level)] for item_level in levels)
            matched = [row for row in scoped if float(row["probability"]) >= threshold]
            covered = {
                (row["node_level"], row["human_node_id"])
                for row in matched
            }
            probabilities = [float(row["probability"]) for row in scoped]
            per_run.append(
                {
                    "run_id": run["run_id"],
                    "paper_id": run["paper"],
                    "paper_group": run["paper"][0],
                    "model": run["model"],
                    "group": run["group"],
                    "condition": run["condition"],
                    "tier": run["tier"],
                    "repetition": run["repetition"],
                    "level": level,
                    "candidate_pairs": sum(candidate_counts[(run["run_id"], item_level)] for item_level in levels),
                    "human_nodes": human_count,
                    "ai_nodes": ai_count,
                    "ai_to_human_node_ratio": ai_count / human_count if human_count else None,
                    "matched_ai_nodes": len(matched),
                    "unmatched_ai_nodes": ai_count - len(matched),
                    "ai_match_coverage": len(matched) / ai_count if ai_count else None,
                    "covered_human_nodes": len(covered),
                    "human_reference_coverage": len(covered) / human_count if human_count else None,
                    "mean_best_probability": statistics.fmean(probabilities) if probabilities else None,
                    "median_best_probability": statistics.median(probabilities) if probabilities else None,
                }
            )

    write_csv(root / "per_run_comparison.csv", per_run)
    all_rows = [row for row in per_run if row["level"] == "ALL"]
    by_level = aggregate(per_run, ("level",))
    by_paper_group_model = aggregate(all_rows, ("paper_group", "model"))
    by_model_condition_tier = aggregate(all_rows, ("model", "condition", "tier"))
    by_model_group = aggregate(all_rows, ("model", "group"))
    by_paper = aggregate(all_rows, ("paper_id", "model"))
    write_csv(root / "aggregate_by_level.csv", by_level)
    write_csv(root / "aggregate_by_paper_group_model.csv", by_paper_group_model)
    write_csv(root / "aggregate_by_model_condition_tier.csv", by_model_condition_tier)
    write_csv(root / "aggregate_by_model_group.csv", by_model_group)
    write_csv(root / "aggregate_by_paper.csv", by_paper)

    overall = next(row for row in by_level if row["level"] == "ALL")
    summary = {
        "scope": manifest["scope"],
        "threshold": threshold,
        "probability_rule": "mean of forward and reversed claim-pair probabilities",
        "runs": manifest["runs"],
        "papers": manifest["papers"],
        "candidate_pairs": manifest["candidate_pairs"],
        "bidirectional_scores": manifest["bidirectional_scores"],
        "overall": overall,
        "by_level": by_level,
        "by_paper_group_model": by_paper_group_model,
        "by_model_condition_tier": by_model_condition_tier,
        "limitations": [
            "Metrics quantify semantic alignment to the supplied human trees, not factual correctness or citation quality.",
            "No new pairwise human gold labels were supplied; coverage values are not precision, recall, or F1.",
            "A human node counts as covered within a run when it is the best human match of at least one threshold-passing AI node.",
            "Comparisons across A/B/C paper groups can mix topic and dataset differences.",
        ],
    }
    write_json = root.joinpath("comparison_summary.json").write_text
    write_json(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = f"""# AI 与人类基线全量比较

日期：2026-11-24

## 实验范围

- 论文：A01–A10、B01–B10、C01–C10，共 30 篇。
- AI：每篇 60 轮，共 1,800 轮；deepseek-flash 与 deepseek-pro 各 900 轮。
- 设计：2 个条件（A/Q）× 3 个档位（L/M/S）× 5 次重复 × 2 个模型。
- 只比较同篇、同层级的 B–B 和 C–C 节点。
- JEV 模型：已微调的 BAAI/bge-reranker-v2-m3；阈值 {threshold:.9f}；正反顺序概率取平均。

## 总体结果

- 候选命题对：{manifest['candidate_pairs']:,}；双向模型打分：{manifest['bidirectional_scores']:,}。
- AI 节点机会数：{overall['ai_nodes']:,}；人类节点参照机会数：{overall['human_node_opportunities']:,}。
- 达阈值 AI 节点：{overall['matched_ai_nodes']:,}，AI 匹配覆盖率：{overall['ai_match_coverage']:.2%}。
- 被最佳匹配覆盖的人类节点机会数：{overall['covered_human_node_opportunities']:,}，人类参照覆盖率：{overall['human_reference_coverage']:.2%}。

## 输出文件

- `per_run_comparison.csv`：1,800 轮 × B/C/总体的逐轮结果。
- `aggregate_by_level.csv`：B/C/总体汇总。
- `aggregate_by_paper_group_model.csv`：A/B/C × 模型汇总。
- `aggregate_by_model_condition_tier.csv`：模型 × 条件 × 档位汇总。
- `aggregate_by_model_group.csv`：模型 × 30 个实验组汇总。
- `aggregate_by_paper.csv`：逐论文、逐模型汇总。
- `predictions.jsonl`：全部候选对概率，供审计与后续复算。

## 解释边界

结果衡量 AI 论证树相对人类参照树的语义对齐与内容覆盖，不等同于事实正确率、引文准确性或人工质量评分。没有新增逐对人工金标准，因此不能把覆盖率解释为 Precision、Recall 或 F1。
"""
    (root / "AI_vs_HUMAN_FULL_REPORT_20261124.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
