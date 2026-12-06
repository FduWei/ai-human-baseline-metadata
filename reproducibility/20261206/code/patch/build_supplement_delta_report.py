from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


RUN_ID = "B05|deepseek-flash|QL_R1"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-summary", required=True)
    parser.add_argument("--revised-summary", required=True)
    parser.add_argument("--per-run", required=True)
    parser.add_argument("--supplement-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    base = load(Path(args.base_summary))
    revised = load(Path(args.revised_summary))
    supplement = load(Path(args.supplement_manifest))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    with Path(args.per_run).open("r", encoding="utf-8-sig", newline="") as stream:
        run_rows = [row for row in csv.DictReader(stream) if row["run_id"] == RUN_ID]
    if len(run_rows) != 3:
        raise ValueError(f"expected B, C and ALL rows for {RUN_ID}, got {len(run_rows)}")
    run_by_level = {row["level"]: row for row in run_rows}

    old = base["overall"]
    new = revised["overall"]
    fields = (
        "candidate_pairs",
        "ai_nodes",
        "matched_ai_nodes",
        "ai_match_coverage",
        "covered_human_node_opportunities",
        "human_reference_coverage",
        "mean_run_ai_match_coverage",
        "mean_run_human_reference_coverage",
    )
    changes = {
        field: {"base": old[field], "revised": new[field], "delta": new[field] - old[field]}
        for field in fields
    }
    result = {
        "revision": supplement["revision"],
        "run_id": RUN_ID,
        "source_zip_sha256": supplement["source_zip_sha256"],
        "source_tree_sha256": supplement["source_tree_sha256"],
        "supplement": {
            "ai_nodes": supplement["ai_nodes"],
            "ai_B_nodes": supplement["ai_B_nodes"],
            "ai_C_nodes": supplement["ai_C_nodes"],
            "candidate_pairs": supplement["candidate_pairs"],
            "bidirectional_scores": supplement["bidirectional_scores"],
            "validation_errors": supplement["source_input_manifest"]["validation_errors"],
        },
        "run_results": run_by_level,
        "overall_changes": changes,
        "revised_overall": new,
    }
    (output / "supplement_delta.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    all_row = run_by_level["ALL"]
    report = f"""# B05 / deepseek-flash / QL_R1 补测修订报告

日期：2026-12-02

## 补测内容

- 补测对象：`{RUN_ID}`。
- 原状态：论证树为空，B/C 节点均为 0。
- 新树：{supplement['ai_B_nodes']} 个 B 节点、{supplement['ai_C_nodes']} 个 C 节点，共 {supplement['ai_nodes']} 个节点。
- 新增候选命题对：{supplement['candidate_pairs']} 对；正反向打分 {supplement['bidirectional_scores']} 次。
- 输入校验错误：{len(supplement['source_input_manifest']['validation_errors'])}。
- 推理配置：冻结模型与阈值不变，batch size 128，正反顺序概率取平均。

## 该轮结果

- 达阈值 AI 节点：{all_row['matched_ai_nodes']} / {all_row['ai_nodes']}。
- AI 匹配覆盖率：{float(all_row['ai_match_coverage']):.2%}。
- 覆盖人类节点：{all_row['covered_human_nodes']} / {all_row['human_nodes']}。
- 人类参照覆盖率：{float(all_row['human_reference_coverage']):.2%}。
- 平均最佳匹配概率：{float(all_row['mean_best_probability']):.6f}。

## 全量总体变化

| 指标 | 补测前 | 补测后 | 变化 |
|---|---:|---:|---:|
| 候选命题对 | {old['candidate_pairs']:,} | {new['candidate_pairs']:,} | {changes['candidate_pairs']['delta']:+,} |
| AI 节点 | {old['ai_nodes']:,} | {new['ai_nodes']:,} | {changes['ai_nodes']['delta']:+,} |
| 达阈值 AI 节点 | {old['matched_ai_nodes']:,} | {new['matched_ai_nodes']:,} | {changes['matched_ai_nodes']['delta']:+,} |
| AI 匹配覆盖率 | {old['ai_match_coverage']:.4%} | {new['ai_match_coverage']:.4%} | {changes['ai_match_coverage']['delta']:+.4%} |
| 被覆盖人类节点机会数 | {old['covered_human_node_opportunities']:,} | {new['covered_human_node_opportunities']:,} | {changes['covered_human_node_opportunities']['delta']:+,} |
| 人类参照覆盖率 | {old['human_reference_coverage']:.4%} | {new['human_reference_coverage']:.4%} | {changes['human_reference_coverage']['delta']:+.4%} |

## 审计边界

本次只替换原来为空的一个运行，不改变其他 1,799 轮、微调模型、冻结阈值或统计口径。原始全量结果保留在 `claim_matching_ai_vs_human_full_20261124`，修订结果单独保存在 `claim_matching_ai_vs_human_full_20261202_patch1`。
"""
    (output / "SUPPLEMENT_REPORT_20261202.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
