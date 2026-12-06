from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


PIPELINE = Path("/data/claim_matching_ai_vs_human_20261111/code")
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from claimmatch.core import sha256_bytes, sha256_file, write_json, write_jsonl  # noqa: E402
from claimmatch.fdu_adapter import convert_tree  # noqa: E402


PAPER = "B05"
MODEL = "deepseek-flash"
GROUP = "QL_R1"
RUN_ID = f"{PAPER}|{MODEL}|{GROUP}"
TREE_PATH = "QL_R1/run_论证树.json"
TREE_SOURCE = "supplement/B05/deepseek-flash/QL_R1/run_论证树.json"
INPUT_MANIFEST_PATH = "QL_R1/input_manifest.json"


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True)
    parser.add_argument("--human-nodes", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    source_zip = Path(args.zip).resolve()
    human_path = Path(args.human_nodes).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(source_zip) as archive:
        input_manifest = json.loads(archive.read(INPUT_MANIFEST_PATH).decode("utf-8-sig"))
        raw = archive.read(TREE_PATH)
        tree = json.loads(raw.decode("utf-8-sig"))

    expected = {
        "paper": PAPER,
        "model": "DeepSeek-V4.1-Flash",
        "run": GROUP,
        "status": "extracted_and_validated",
    }
    for key, value in expected.items():
        if input_manifest.get(key) != value:
            raise ValueError(f"input_manifest.{key}: expected {value!r}, got {input_manifest.get(key)!r}")
    if input_manifest.get("validation_errors") != []:
        raise ValueError(f"supplement has validation errors: {input_manifest.get('validation_errors')}")
    tree_sha = sha256_bytes(raw)
    if tree_sha != input_manifest.get("output_tree_sha256"):
        raise ValueError("tree SHA-256 does not match input_manifest")

    ai_rows, warnings = convert_tree(tree, TREE_SOURCE, tree_sha, "2026-12-02-supplement")
    for row in ai_rows:
        original = row["node_id"]
        row["node_id"] = f"{MODEL}|{GROUP}|{original}"
        row["original_node_id"] = original
        row["run_id"] = RUN_ID
        row["model"] = MODEL
        row["group"] = GROUP
        row["generation_condition"] = "Q"
        row["tier"] = "L"
        row["repetition"] = 1
        row["source_layout"] = "supplement_20261202"
    ai_rows.sort(key=lambda row: (row["node_level"], row["node_id"]))

    if Counter(row["node_level"] for row in ai_rows) != Counter({"B": 5, "C": 17}):
        raise ValueError("expected exactly 5 B nodes and 17 C nodes")

    human_rows = [row for row in read_jsonl(human_path) if row["paper_id"] == PAPER]
    human_by_level: dict[str, list[dict]] = defaultdict(list)
    for row in human_rows:
        human_by_level[row["node_level"]].append(row)
    if Counter(row["node_level"] for row in human_rows) != Counter({"B": 8, "C": 49}):
        raise ValueError("unexpected B05 human baseline counts")

    pairs: list[dict] = []
    for generated in ai_rows:
        for human in human_by_level[generated["node_level"]]:
            pair_key = (
                f'{RUN_ID}|{generated["node_level"]}|{human["node_id"]}|'
                f'{generated["original_node_id"]}'
            )
            pairs.append(
                {
                    "pair_id": hashlib.sha256(pair_key.encode("utf-8")).hexdigest()[:20],
                    "paper_id": PAPER,
                    "run_id": RUN_ID,
                    "model": MODEL,
                    "group": GROUP,
                    "generation_condition": "Q",
                    "tier": "L",
                    "repetition": 1,
                    "source_layout": "supplement_20261202",
                    "node_level": generated["node_level"],
                    "human_node_id": human["node_id"],
                    "generated_node_id": generated["node_id"],
                    "generated_original_node_id": generated["original_node_id"],
                    "node_id_1": human["node_id"],
                    "node_id_2": generated["node_id"],
                    "claim_1": human["text"],
                    "claim_2": generated["text"],
                }
            )

    ai_path = output / "supplement_ai_nodes.jsonl"
    pairs_path = output / "supplement_candidate_pairs.jsonl"
    write_jsonl(ai_path, ai_rows)
    write_jsonl(pairs_path, pairs)
    manifest = {
        "revision": "2026-12-02-supplement-1",
        "run_id": RUN_ID,
        "paper": PAPER,
        "model": MODEL,
        "group": GROUP,
        "condition": "Q",
        "tier": "L",
        "repetition": 1,
        "source_zip": str(source_zip),
        "source_zip_sha256": sha256_file(source_zip),
        "source_tree": TREE_SOURCE,
        "source_tree_sha256": tree_sha,
        "source_input_manifest": input_manifest,
        "ai_nodes": len(ai_rows),
        "ai_B_nodes": 5,
        "ai_C_nodes": 17,
        "human_B_nodes": 8,
        "human_C_nodes": 49,
        "candidate_pairs": len(pairs),
        "bidirectional_scores": len(pairs) * 2,
        "warnings": warnings,
        "files": {
            "ai_nodes": {"path": ai_path.name, "sha256": sha256_file(ai_path)},
            "candidate_pairs": {"path": pairs_path.name, "sha256": sha256_file(pairs_path)},
        },
    }
    if len(pairs) != 873:
        raise ValueError(f"expected 873 candidate pairs, got {len(pairs)}")
    write_json(output / "supplement_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
