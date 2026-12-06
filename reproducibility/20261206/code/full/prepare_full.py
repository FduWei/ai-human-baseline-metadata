from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "github_upload_claim_matching_20261030"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from claimmatch.core import sha256_bytes, sha256_file, write_json, write_jsonl  # noqa: E402
from claimmatch.fdu_adapter import convert_tree  # noqa: E402


PAPER_RE = re.compile(r"^[ABC]\d{2}$")
GROUP_RE = re.compile(r"^[AQ][LMS]_R[1-5]$")
DIRECT_RE = re.compile(
    r"^正式生成/(?P<paper>[ABC]\d{2})/(?P<model>deepseek-(?:flash|pro))/"
    r"(?P<group>[AQ][LMS]_R[1-5])/run_论证树\.json$"
)
ALIGNED_FLASH_RE = re.compile(
    r"^正式生成/(?P<paper>B\d{2})/对齐结果/(?P<model>deepseek-flash)/"
    r"(?P<group>[AQ][LMS]_R[1-5])/run_论证树\.json$"
)


def read_tree(archive: zipfile.ZipFile, path: str) -> tuple[dict, bytes]:
    raw = archive.read(path)
    value = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: root must be an object")
    return value, raw


def parse_ai_paths(names: list[str]) -> list[dict]:
    rows: list[dict] = []
    for path in names:
        match = DIRECT_RE.fullmatch(path) or ALIGNED_FLASH_RE.fullmatch(path)
        if not match:
            continue
        item = match.groupdict()
        group = item["group"]
        item.update(
            {
                "path": path,
                "condition": group[0],
                "tier": group[1],
                "repetition": int(group[-1]),
                "run_id": f'{item["paper"]}|{item["model"]}|{group}',
                "source_layout": "aligned_flash" if "/对齐结果/" in path else "direct",
            }
        )
        rows.append(item)
    rows.sort(key=lambda row: (row["paper"], row["model"], row["group"]))
    return rows


def validate_design(runs: list[dict]) -> None:
    expected_papers = [f"{prefix}{index:02d}" for prefix in "ABC" for index in range(1, 11)]
    papers = sorted({row["paper"] for row in runs})
    if papers != expected_papers:
        raise ValueError(f"unexpected paper set: {papers}")
    if len(runs) != 1800:
        raise ValueError(f"expected 1800 independent runs, found {len(runs)}")
    run_ids = [row["run_id"] for row in runs]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("duplicate run_id values")
    by_paper = Counter(row["paper"] for row in runs)
    if set(by_paper.values()) != {60}:
        raise ValueError(f"each paper must have 60 runs: {dict(sorted(by_paper.items()))}")
    by_model = Counter(row["model"] for row in runs)
    if by_model != Counter({"deepseek-flash": 900, "deepseek-pro": 900}):
        raise ValueError(f"unexpected model balance: {by_model}")
    by_group = Counter(row["group"] for row in runs)
    if len(by_group) != 30 or set(by_group.values()) != {60}:
        raise ValueError(f"unexpected group balance: {by_group}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-zip", required=True)
    parser.add_argument("--baseline-zip", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    full_zip = Path(args.full_zip).resolve()
    baseline_zip = Path(args.baseline_zip).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    human_rows: list[dict] = []
    ai_rows: list[dict] = []
    warnings: list[str] = []
    run_manifest: list[dict] = []

    with zipfile.ZipFile(full_zip) as full_archive, zipfile.ZipFile(baseline_zip) as baseline_archive:
        runs = parse_ai_paths(full_archive.namelist())
        validate_design(runs)

        for paper in [f"{prefix}{index:02d}" for prefix in "ABC" for index in range(1, 11)]:
            if paper.startswith("B"):
                archive = full_archive
                human_path = f"正式生成/{paper}/对齐结果/A_human_baseline/run_论证树.json"
                source_label = f"full_zip::{human_path}"
            else:
                archive = baseline_archive
                human_path = f"人类参照/{paper}/run_论证树.json"
                source_label = f"baseline_zip::{human_path}"
            tree, raw = read_tree(archive, human_path)
            converted, item_warnings = convert_tree(
                tree, source_label, sha256_bytes(raw), "2026-11-24"
            )
            human_rows.extend(converted)
            warnings.extend(item_warnings)

        for run in runs:
            tree, raw = read_tree(full_archive, run["path"])
            converted, item_warnings = convert_tree(
                tree, run["path"], sha256_bytes(raw), "2026-11-24"
            )
            for row in converted:
                original_node_id = row["node_id"]
                row["node_id"] = f'{run["model"]}|{run["group"]}|{original_node_id}'
                row["original_node_id"] = original_node_id
                row["run_id"] = run["run_id"]
                row["model"] = run["model"]
                row["group"] = run["group"]
                row["generation_condition"] = run["condition"]
                row["tier"] = run["tier"]
                row["repetition"] = run["repetition"]
                row["source_layout"] = run["source_layout"]
            ai_rows.extend(converted)
            warnings.extend(item_warnings)
            run_manifest.append(
                {
                    **run,
                    "source_sha256": sha256_bytes(raw),
                    "ai_nodes": len(converted),
                    "ai_B_nodes": sum(row["node_level"] == "B" for row in converted),
                    "ai_C_nodes": sum(row["node_level"] == "C" for row in converted),
                }
            )

    human_rows.sort(key=lambda row: (row["paper_id"], row["node_level"], row["node_id"]))
    ai_rows.sort(key=lambda row: (row["run_id"], row["node_level"], row["node_id"]))
    human_path = output / "human_nodes.jsonl"
    ai_path = output / "ai_nodes_full.jsonl"
    pairs_path = output / "candidate_pairs.jsonl"
    write_jsonl(human_path, human_rows)
    write_jsonl(ai_path, ai_rows)

    human_by_scope: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in human_rows:
        human_by_scope[(row["paper_id"], row["node_level"])].append(row)

    pair_count = 0
    pair_counts_by_run: Counter = Counter()
    digest = hashlib.sha256()
    with pairs_path.open("w", encoding="utf-8", newline="\n") as stream:
        for generated in ai_rows:
            scope = (generated["paper_id"], generated["node_level"])
            for human in human_by_scope[scope]:
                pair_key = (
                    f'{generated["run_id"]}|{generated["node_level"]}|'
                    f'{human["node_id"]}|{generated["original_node_id"]}'
                )
                row = {
                    "pair_id": hashlib.sha256(pair_key.encode("utf-8")).hexdigest()[:20],
                    "paper_id": generated["paper_id"],
                    "run_id": generated["run_id"],
                    "model": generated["model"],
                    "group": generated["group"],
                    "generation_condition": generated["generation_condition"],
                    "tier": generated["tier"],
                    "repetition": generated["repetition"],
                    "source_layout": generated["source_layout"],
                    "node_level": generated["node_level"],
                    "human_node_id": human["node_id"],
                    "generated_node_id": generated["node_id"],
                    "generated_original_node_id": generated["original_node_id"],
                    "node_id_1": human["node_id"],
                    "node_id_2": generated["node_id"],
                    "claim_1": human["text"],
                    "claim_2": generated["text"],
                }
                encoded = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
                stream.write(encoded.decode("utf-8"))
                digest.update(encoded)
                pair_count += 1
                pair_counts_by_run[generated["run_id"]] += 1

    human_counts = Counter((row["paper_id"], row["node_level"]) for row in human_rows)
    for run in run_manifest:
        run["human_B_nodes"] = human_counts[(run["paper"], "B")]
        run["human_C_nodes"] = human_counts[(run["paper"], "C")]
        run["candidate_pairs"] = pair_counts_by_run[run["run_id"]]

    manifest = {
        "scope": "all 1800 independent AI runs versus the corresponding 30 human references",
        "exclusions": [
            "456 run_论证树_原Pro备份.json backup files",
            "derived reports and non-tree files",
        ],
        "full_zip": str(full_zip),
        "full_zip_sha256": sha256_file(full_zip),
        "baseline_zip": str(baseline_zip),
        "baseline_zip_sha256": sha256_file(baseline_zip),
        "papers": 30,
        "runs": len(run_manifest),
        "runs_by_model": dict(sorted(Counter(row["model"] for row in run_manifest).items())),
        "runs_by_paper_prefix": dict(
            sorted(Counter(row["paper"][0] for row in run_manifest).items())
        ),
        "runs_by_group": dict(sorted(Counter(row["group"] for row in run_manifest).items())),
        "human_nodes": len(human_rows),
        "human_by_level": dict(sorted(Counter(row["node_level"] for row in human_rows).items())),
        "ai_nodes": len(ai_rows),
        "ai_by_level": dict(sorted(Counter(row["node_level"] for row in ai_rows).items())),
        "candidate_pairs": pair_count,
        "bidirectional_scores": pair_count * 2,
        "runs_detail": run_manifest,
        "warnings": warnings,
        "files": {
            "human_nodes": {"path": human_path.name, "sha256": sha256_file(human_path)},
            "ai_nodes": {"path": ai_path.name, "sha256": sha256_file(ai_path)},
            "candidate_pairs": {"path": pairs_path.name, "sha256": digest.hexdigest()},
        },
    }
    write_json(output / "full_selection_manifest.json", manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "runs_detail"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
