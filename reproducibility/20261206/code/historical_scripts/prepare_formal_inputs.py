"""Prepare audited 30-paper inputs for the formal FDU experiment.

This is deterministic and makes no API calls. It derives S/M/L pools from the
authoritative workbook, preserves the current human trees as round 1, and
materializes clean article inputs for an independently generated round 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import openpyxl


TREE_NAME = "run_论证树.json"
PAPER_IDS = [f"{group}{number:02d}" for group in "ABC" for number in range(1, 11)]
TIER_COLUMN = {"S": "引用片段", "M": "史料原文_200字", "L": "史料原文_400字"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def find_trees(repo: Path) -> dict[str, Path]:
    trees: dict[str, Path] = {}
    for path in repo.rglob(TREE_NAME):
        relative = path.relative_to(repo).as_posix()
        if relative.startswith("归档/"):
            continue
        paper = path.parent.name.upper()
        if paper in PAPER_IDS:
            if paper in trees:
                raise ValueError(f"duplicate current tree for {paper}: {trees[paper]} and {path}")
            trees[paper] = path
    missing = sorted(set(PAPER_IDS) - set(trees))
    if missing:
        raise ValueError(f"missing current trees: {missing}")
    return trees


def read_workbook(path: Path) -> tuple[dict[str, list[dict[str, str]]], list[str]]:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.worksheets[0]
    rows = sheet.iter_rows(values_only=True)
    headers = [str(item or "").strip() for item in next(rows)]
    required = {"篇目", "论文", "史料编号", "史料文本", "引用片段", "史料原文_200字", "史料原文_400字"}
    if not required.issubset(headers):
        raise ValueError(f"workbook lacks columns: {sorted(required - set(headers))}")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    warnings: list[str] = []
    seen: set[tuple[str, str]] = set()
    for row_no, values in enumerate(rows, 2):
        record = {header: str(value or "").strip() for header, value in zip(headers, values)}
        paper, material = record["篇目"].upper(), record["史料编号"]
        if not any(record.values()):
            continue
        if paper not in PAPER_IDS:
            warnings.append(f"row {row_no}: unknown paper {paper!r}")
            continue
        if not material:
            warnings.append(f"row {row_no}: missing material id")
            continue
        identity = (paper, material)
        if identity in seen:
            raise ValueError(f"row {row_no}: duplicate paper/material {identity}")
        seen.add(identity)
        record["_row"] = str(row_no)
        grouped[paper].append(record)
    workbook.close()
    return grouped, warnings


def source_pool(paper: str, title: str, rows: list[dict[str, str]], tier: str, workbook_hash: str) -> dict[str, Any]:
    sources = []
    missing_text = []
    for index, row in enumerate(rows, 1):
        text = row[TIER_COLUMN[tier]] or row["引用片段"]
        if not text:
            missing_text.append(row["史料编号"])
        citation = row["史料文本"]
        sources.append({
            "source_id": row["史料编号"],
            "title": citation,
            "dynasty": "",
            "passages": [{
                "passage_id": f"S{index}",
                "original_id": row["史料编号"],
                "text": text,
                "source_full": citation,
                "volume": "",
                "context": row["史料原文_400字"],
                "workbook_row": int(row["_row"]),
            }],
        })
    return {
        "metadata": {
            "version": "formal-fdu-v1",
            "paper_id": paper,
            "paper_title": title,
            "tier": tier,
            "historical_input": True,
            "source": "史料总库.xlsx",
            "source_sha256": workbook_hash,
            "tier_definition": {"S": "引用片段", "M": "200字上下文", "L": "400字上下文"}[tier],
        },
        "statistics": {"total_sources": len(sources), "total_passages": len(sources), "missing_text": missing_text},
        "sources": sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    repo, output = Path(args.repo), Path(args.output)
    if output.exists():
        if not args.force:
            raise FileExistsError(f"output already exists: {output}")
        if output.resolve() in {Path.cwd().resolve(), repo.resolve()}:
            raise ValueError("refusing to replace cwd or repository")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    workbook_path = repo / "流水线" / "史料总库.xlsx"
    workbook_hash = sha256(workbook_path)
    trees = find_trees(repo)
    workbook_rows, warnings = read_workbook(workbook_path)
    manifest: dict[str, Any] = {
        "version": "formal-fdu-inputs-v1",
        "source_repo": str(repo.resolve()),
        "workbook": str(workbook_path.resolve()),
        "workbook_sha256": workbook_hash,
        "papers": {},
        "warnings": warnings,
    }

    for paper in PAPER_IDS:
        tree_path = trees[paper]
        tree = json.loads(tree_path.read_text(encoding="utf-8-sig"))
        table = tree["encoding_table"]
        title = str(tree.get("meta", {}).get("paper_title") or paper).replace("\\*", "").strip()
        a_nodes = table.get("A_level") or []
        if not a_nodes or not str(a_nodes[0].get("claim", "")).strip():
            raise ValueError(f"{paper}: missing A claim")
        central_claim = str(a_nodes[0]["claim"]).strip()
        question = f"围绕《{title}》所讨论的历史问题，相关现象、形成原因、发展过程及历史影响是什么？"
        paper_dir = output / "papers" / paper
        round1 = paper_dir / "human_round1" / TREE_NAME
        round1.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tree_path, round1)

        clean = {
            "meta": {
                "paper_id": paper,
                "paper_title": title,
                "source_tree": str(tree_path.relative_to(repo).as_posix()),
                "source_tree_sha256": sha256(tree_path),
            },
            "paragraphs": tree.get("paragraphs", []),
            "materials": table.get("M_level", []),
        }
        write_json(paper_dir / "human_round2_input" / "00_原文" / "原文_clean_自然段.json", clean)
        write_json(paper_dir / "experiment_identity.json", {
            "paper_id": paper,
            "paper_title": title,
            "neutral_question": question,
            "central_claim": central_claim,
            "generation_models": ["gpt-6.1-sol", "gpt-5.6-sol"],
            "conditions": ["QS", "QM", "QL", "AS", "AM", "AL"],
            "repetitions": [1, 2, 3],
            "reasoning_effort": "medium",
        })

        rows = workbook_rows.get(paper, [])
        if rows:
            for tier in "SML":
                write_json(
                    paper_dir / "source_pools" / f"source_pool_{tier}.json",
                    source_pool(paper, title, rows, tier, workbook_hash),
                )
        else:
            write_json(paper_dir / "DATA_GAP.json", {
                "paper_id": paper,
                "status": "blocked_missing_source_pool",
                "missing": ["S", "M", "L"],
                "reason": "史料总库.xlsx 首表不存在该篇目的明细行，不能从论文引文或正文伪造方案要求的史料上下文。",
                "required_action": "补充该篇目的史料明细（史料编号、引用片段、200字原文、400字原文）。",
            })

        tree_material_ids = {str(item.get("id")) for item in table.get("M_level", []) if item.get("id")}
        workbook_material_ids = {row["史料编号"] for row in rows}
        manifest["papers"][paper] = {
            "title": title,
            "tree_sha256": sha256(tree_path),
            "paragraphs": len(tree.get("paragraphs", [])),
            "B_nodes": len(table.get("B_level", [])),
            "C_nodes": len(table.get("C_level", [])),
            "tree_materials": len(tree_material_ids),
            "workbook_materials": len(workbook_material_ids),
            "materials_in_both": len(tree_material_ids & workbook_material_ids),
            "tree_only_materials": sorted(tree_material_ids - workbook_material_ids),
            "workbook_only_materials": sorted(workbook_material_ids - tree_material_ids),
            "source_pool_status": "ready" if rows else "blocked_missing_source_pool",
        }

    ready_papers = sum(
        item["source_pool_status"] == "ready" for item in manifest["papers"].values()
    )
    manifest["totals"] = {
        "papers": len(PAPER_IDS),
        "source_pool_ready_papers": ready_papers,
        "source_pool_blocked_papers": len(PAPER_IDS) - ready_papers,
        "workbook_material_rows": sum(len(rows) for rows in workbook_rows.values()),
        "planned_generated_papers": len(PAPER_IDS) * 2 * 6 * 3,
        "generation_ready_papers": ready_papers * 2 * 6 * 3,
        "generation_blocked_papers": (len(PAPER_IDS) - ready_papers) * 2 * 6 * 3,
        "planned_second_round_trees": len(PAPER_IDS),
        "planned_generated_trees": len(PAPER_IDS) * 2 * 6 * 3,
    }
    write_json(output / "input_manifest.json", manifest)
    print(json.dumps(manifest["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
