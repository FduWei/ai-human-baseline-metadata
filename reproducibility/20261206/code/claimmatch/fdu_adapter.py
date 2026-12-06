from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .core import lexical_similarity, sha256_bytes, sha256_file, utc_now, write_json, write_jsonl


TREE_NAME = "run_论证树.json"


def _load_json_bytes(raw: bytes, source: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{source}: invalid UTF-8 JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{source}: root must be a JSON object")
    return value


def _paper_id(path: str, value: dict[str, Any]) -> str:
    parts = Path(path.replace("\\", "/")).parts
    for part in reversed(parts):
        if len(part) == 3 and part[0].upper() in {"A", "B", "C"} and part[1:].isdigit():
            return part.upper()
    meta = value.get("meta", {})
    for key in ("paper_id", "sample_id", "id"):
        candidate = meta.get(key) if isinstance(meta, dict) else None
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    raise ValueError(f"{path}: cannot infer paper_id")


def _as_list(table: dict[str, Any], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    for key in keys:
        value = table.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def convert_tree(value: dict[str, Any], source: str, source_sha256: str, revision: str) -> tuple[list[dict[str, Any]], list[str]]:
    paper = _paper_id(source, value)
    table = value.get("encoding_table")
    if not isinstance(table, dict):
        raise ValueError(f"{source}: encoding_table must be an object")
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []

    for level, keys, text_key in (
        ("B", ("B_level", "B", "b_level"), "claim"),
        ("C", ("C_level", "C", "c_level"), "text"),
    ):
        nodes = _as_list(table, keys)
        if not nodes:
            warnings.append(f"{source}: no {level} nodes")
        for index, node in enumerate(nodes, 1):
            node_id = node.get("id")
            text = node.get(text_key)
            if not isinstance(node_id, str) or not node_id.strip():
                warnings.append(f"{source}: {level}[{index}] lacks id")
                continue
            if not isinstance(text, str) or not text.strip():
                warnings.append(f"{source}: {node_id} lacks {text_key}")
                continue
            row: dict[str, Any] = {
                "paper_id": paper,
                "node_id": node_id.strip(),
                "node_level": level,
                "text": text.strip(),
                "source_path": source,
                "source_sha256": source_sha256,
                "source_revision": revision,
            }
            parent = node.get("parent")
            if isinstance(parent, str) and parent.strip():
                row["section_id"] = parent.strip()
            if level == "B":
                # B.parent is normally A1 for every section, so it is not a
                # discriminating pairing key. The stable B id identifies the section.
                row["section_id"] = row["node_id"]
            else:
                anchor = node.get("anchor")
                if isinstance(anchor, str) and anchor.strip():
                    row["paragraph_anchor"] = anchor.strip()
                else:
                    warnings.append(f"{source}: {node_id} lacks C anchor")
            rows.append(row)
    return rows, warnings


def _finalize(entries: Iterable[tuple[str, bytes]], output: str, revision: str, source_kind: str, force: bool) -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    inputs: list[dict[str, Any]] = []
    for source, raw in sorted(entries):
        digest = sha256_bytes(raw)
        tree = _load_json_bytes(raw, source)
        rows, item_warnings = convert_tree(tree, source, digest, revision)
        all_rows.extend(rows)
        warnings.extend(item_warnings)
        inputs.append({"path": source, "sha256": digest, "nodes": len(rows)})
    if not inputs:
        raise ValueError(f"no {TREE_NAME} files found")

    identities = Counter((row["paper_id"], row["node_id"]) for row in all_rows)
    duplicates = [f"{paper}/{node}" for (paper, node), count in identities.items() if count > 1]
    if duplicates:
        raise ValueError("duplicate paper/node identities: " + ", ".join(sorted(duplicates)[:50]))
    all_rows.sort(key=lambda row: (row["paper_id"], row["node_level"], row["node_id"]))
    target = Path(output)
    if target.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {target}")
    count = write_jsonl(target, all_rows)
    by_level = Counter(row["node_level"] for row in all_rows)
    by_paper = Counter(row["paper_id"] for row in all_rows)
    manifest = {
        "created_at": utc_now(),
        "source_kind": source_kind,
        "source_revision": revision,
        "output": str(target.resolve()),
        "output_sha256": sha256_file(target),
        "tree_files": len(inputs),
        "node_count": count,
        "counts_by_level": dict(sorted(by_level.items())),
        "counts_by_paper": dict(sorted(by_paper.items())),
        "inputs": inputs,
        "warnings": warnings,
    }
    write_json(str(target) + ".manifest.json", manifest)
    return manifest


def import_fdu_directory(root: str, output: str, group: str = "all", force: bool = False) -> dict[str, Any]:
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(base)
    group_upper = group.upper()
    entries: list[tuple[str, bytes]] = []
    for path in base.rglob(TREE_NAME):
        relative = path.relative_to(base).as_posix()
        paper = next((part.upper() for part in path.parts if len(part) == 3 and part[0].upper() in {"A", "B", "C"} and part[1:].isdigit()), "")
        if group_upper != "ALL" and not paper.startswith(group_upper):
            continue
        entries.append((relative, path.read_bytes()))
    return _finalize(entries, output, "working_tree", "directory", force)


def _git(repo: str, *args: str) -> bytes:
    process = subprocess.run(["git", "-C", repo, *args], check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if process.returncode:
        error = process.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {error}")
    return process.stdout


def import_fdu_git(repo: str, revision: str, output: str, group: str = "A", force: bool = False) -> dict[str, Any]:
    resolved = _git(repo, "rev-parse", f"{revision}^{{commit}}").decode().strip()
    # -z preserves non-ASCII names exactly and avoids core.quotePath escaping.
    paths = [item.decode("utf-8", errors="strict") for item in _git(repo, "ls-tree", "-r", "-z", "--name-only", resolved).split(b"\0") if item]
    prefix = group.upper()
    selected = [path for path in paths if path.endswith("/" + TREE_NAME) and (prefix == "ALL" or f"/{prefix}" in "/" + path)]
    entries = [(path, _git(repo, "show", f"{resolved}:{path}")) for path in selected]
    return _finalize(entries, output, resolved, "git_revision", force)


def audit_runs(run1: str, run2: str, output: str) -> dict[str, Any]:
    def read(path: str) -> dict[tuple[str, str], dict[str, Any]]:
        result: dict[tuple[str, str], dict[str, Any]] = {}
        with Path(path).open("r", encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (str(row["paper_id"]), str(row["node_id"]))
                if key in result:
                    raise ValueError(f"{path}:{line_no}: duplicate {key}")
                result[key] = row
        return result

    left, right = read(run1), read(run2)
    common = sorted(set(left) & set(right))
    per_paper: dict[str, Counter[str]] = defaultdict(Counter)
    similarity_values: list[float] = []
    changed_examples: list[dict[str, Any]] = []
    pairing_key_mismatches: list[dict[str, str]] = []
    exact = 0
    for key in common:
        a, b = left[key], right[key]
        same = a["text"] == b["text"]
        score = lexical_similarity(a["text"], b["text"])
        similarity_values.append(score)
        exact += int(same)
        per_paper[key[0]]["common"] += 1
        per_paper[key[0]]["exact_text"] += int(same)
        per_paper[key[0]]["changed_text"] += int(not same)
        pairing_field = "paragraph_anchor" if a["node_level"] == "C" else "section_id"
        if a.get(pairing_field) != b.get(pairing_field):
            pairing_key_mismatches.append({"paper_id": key[0], "node_id": key[1], "field": pairing_field})
        if not same and len(changed_examples) < 30:
            changed_examples.append({"paper_id": key[0], "node_id": key[1], "level": a["node_level"], "run1": a["text"], "run2": b["text"], "lexical_similarity": round(score, 6)})
    only_left = sorted(set(left) - set(right))
    only_right = sorted(set(right) - set(left))
    result = {
        "created_at": utc_now(),
        "run1": {"path": str(Path(run1).resolve()), "sha256": sha256_file(run1), "nodes": len(left)},
        "run2": {"path": str(Path(run2).resolve()), "sha256": sha256_file(run2), "nodes": len(right)},
        "common_nodes": len(common),
        "exact_text_nodes": exact,
        "changed_text_nodes": len(common) - exact,
        "mean_lexical_similarity": round(sum(similarity_values) / len(similarity_values), 6) if similarity_values else None,
        "only_run1": [{"paper_id": item[0], "node_id": item[1]} for item in only_left],
        "only_run2": [{"paper_id": item[0], "node_id": item[1]} for item in only_right],
        "pairing_key_mismatches": pairing_key_mismatches,
        "counts_by_paper": {paper: dict(sorted(counts.items())) for paper, counts in sorted(per_paper.items())},
        "changed_examples": changed_examples,
        "suitable_as_independent_runs": bool(common and len(common) - exact > 0 and not pairing_key_mismatches),
        "suitability_note": "Structural compatibility only; provenance still must establish independent annotation/extraction.",
    }
    write_json(output, result)
    return result
