from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


RUN_ID = "B05|deepseek-flash|QL_R1"


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_revision(base: Path, addition: Path, output: Path, *, excluded_run: str) -> int:
    count = 0
    with output.open("w", encoding="utf-8", newline="\n") as target:
        for row in read_jsonl(base):
            if row.get("run_id") == excluded_run:
                continue
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
        for row in read_jsonl(addition):
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-work", required=True)
    parser.add_argument("--supplement-work", required=True)
    parser.add_argument("--output-work", required=True)
    args = parser.parse_args()

    base = Path(args.base_work).resolve()
    supplement = Path(args.supplement_work).resolve()
    output = Path(args.output_work).resolve()
    output.mkdir(parents=True, exist_ok=True)

    supplement_manifest = json.loads(
        (supplement / "supplement_manifest.json").read_text(encoding="utf-8")
    )
    if supplement_manifest["run_id"] != RUN_ID:
        raise ValueError("unexpected supplement run")

    shutil.copy2(base / "human_nodes.jsonl", output / "human_nodes.jsonl")
    ai_count = append_revision(
        base / "ai_nodes_full.jsonl",
        supplement / "supplement_ai_nodes.jsonl",
        output / "ai_nodes_full.jsonl",
        excluded_run=RUN_ID,
    )
    prediction_count = append_revision(
        base / "predictions.jsonl",
        supplement / "supplement_predictions.jsonl",
        output / "predictions.jsonl",
        excluded_run=RUN_ID,
    )

    manifest = json.loads((base / "full_selection_manifest.json").read_text(encoding="utf-8"))
    old_run = None
    for run in manifest["runs_detail"]:
        if run["run_id"] == RUN_ID:
            old_run = dict(run)
            run.update(
                {
                    "path": supplement_manifest["source_tree"],
                    "source_sha256": supplement_manifest["source_tree_sha256"],
                    "source_layout": "supplement_20261202",
                    "ai_nodes": supplement_manifest["ai_nodes"],
                    "ai_B_nodes": supplement_manifest["ai_B_nodes"],
                    "ai_C_nodes": supplement_manifest["ai_C_nodes"],
                    "candidate_pairs": supplement_manifest["candidate_pairs"],
                }
            )
            break
    if old_run is None or old_run["ai_nodes"] != 0:
        raise ValueError("base manifest does not contain the expected empty run")

    manifest["ai_nodes"] += supplement_manifest["ai_nodes"]
    manifest["ai_by_level"]["B"] += supplement_manifest["ai_B_nodes"]
    manifest["ai_by_level"]["C"] += supplement_manifest["ai_C_nodes"]
    manifest["candidate_pairs"] += supplement_manifest["candidate_pairs"]
    manifest["bidirectional_scores"] += supplement_manifest["bidirectional_scores"]
    manifest["warnings"] = [
        warning
        for warning in manifest.get("warnings", [])
        if "B05/对齐结果/deepseek-flash/QL_R1/run_论证树.json" not in warning
    ]
    manifest["revision"] = {
        "revision_id": supplement_manifest["revision"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": "Replaced the empty B05/deepseek-flash/QL_R1 tree with the validated supplement.",
        "old_run": old_run,
        "supplement_manifest": supplement_manifest,
    }
    manifest["files"]["human_nodes"] = {
        "path": "human_nodes.jsonl",
        "sha256": sha256(output / "human_nodes.jsonl"),
    }
    manifest["files"]["ai_nodes"] = {
        "path": "ai_nodes_full.jsonl",
        "sha256": sha256(output / "ai_nodes_full.jsonl"),
    }
    manifest["files"]["candidate_pairs"] = {
        "status": "base plus supplement; combined file not materialized",
        "base_sha256": old_run and json.loads((base / "full_selection_manifest.json").read_text(encoding="utf-8"))["files"]["candidate_pairs"]["sha256"],
        "supplement_sha256": supplement_manifest["files"]["candidate_pairs"]["sha256"],
    }
    (output / "full_selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    base_metadata = json.loads(
        (base / "predictions.jsonl.metadata.json").read_text(encoding="utf-8")
    )
    supplement_metadata = json.loads(
        (supplement / "supplement_predictions.jsonl.metadata.json").read_text(encoding="utf-8")
    )
    metadata = dict(base_metadata)
    metadata.update(
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input": "base predictions plus B05/deepseek-flash/QL_R1 supplement",
            "rows": prediction_count,
            "output_sha256": sha256(output / "predictions.jsonl"),
            "revision": supplement_manifest["revision"],
            "base_output_sha256": base_metadata["output_sha256"],
            "supplement_output_sha256": supplement_metadata["output_sha256"],
            "requested_batch_size": 128,
            "actual_batch_size": 128,
            "oom_reductions": 0,
        }
    )
    (output / "predictions.jsonl.metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if ai_count != manifest["ai_nodes"]:
        raise ValueError(f"AI node count mismatch: {ai_count} != {manifest['ai_nodes']}")
    if prediction_count != manifest["candidate_pairs"]:
        raise ValueError(
            f"prediction count mismatch: {prediction_count} != {manifest['candidate_pairs']}"
        )
    print(
        json.dumps(
            {
                "revision": supplement_manifest["revision"],
                "ai_nodes": ai_count,
                "predictions": prediction_count,
                "predictions_sha256": metadata["output_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
