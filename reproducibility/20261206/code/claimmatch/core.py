from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator


LABEL_TO_INT = {"different": 0, "equivalent": 1}
VALID_LEVELS = {"B", "C"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_id(*parts: Any) -> str:
    return sha256_bytes("\x1f".join(str(part) for part in parts).encode("utf-8"))[:24]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: each line must be an object")
            value["_source_line"] = line_no
            rows.append(value)
    return rows


def write_json(path: str | Path, value: Any, *, force: bool = True) -> None:
    target = Path(path)
    if target.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], *, force: bool = True) -> int:
    target = Path(path)
    if target.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            clean = {key: value for key, value in row.items() if not key.startswith("_")}
            stream.write(json.dumps(clean, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def validate_node(row: dict[str, Any], source: str) -> list[str]:
    errors = []
    for field in ("paper_id", "node_id", "node_level", "text"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            errors.append(f"{source}: field {field!r} must be a non-empty string")
    level = str(row.get("node_level", "")).upper()
    if level and level not in VALID_LEVELS:
        errors.append(f"{source}: node_level must be B or C, got {level!r}")
    if level == "C" and not str(row.get("paragraph_anchor", "")).strip():
        errors.append(f"{source}: C node lacks paragraph_anchor")
    if level == "B" and not str(row.get("section_id", "")).strip():
        errors.append(f"{source}: B node lacks section_id")
    return errors


def normalize_node(row: dict[str, Any]) -> dict[str, Any]:
    result = {key: value for key, value in row.items() if not key.startswith("_")}
    for key in ("paper_id", "node_id", "node_level", "text", "paragraph_anchor", "section_id"):
        if key in result and isinstance(result[key], str):
            result[key] = result[key].strip()
    result["node_level"] = str(result.get("node_level", "")).upper()
    return result


def char_ngrams(text: str, n: int = 2) -> set[str]:
    compact = re.sub(r"\s+", "", text.lower())
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[index : index + n] for index in range(len(compact) - n + 1)}


def lexical_similarity(left: str, right: str) -> float:
    a, b = char_ngrams(left), char_ngrams(right)
    return len(a & b) / len(a | b) if a or b else 0.0


def pair_record(left: dict[str, Any], right: dict[str, Any], label: str, source: str, **extra: Any) -> dict[str, Any]:
    row = {
        "pair_id": stable_id(left["paper_id"], left["node_id"], right["node_id"]),
        "paper_id": left["paper_id"],
        "node_level": left["node_level"],
        "node_id_1": left["node_id"],
        "node_id_2": right["node_id"],
        "claim_1": left["text"],
        "claim_2": right["text"],
        "label": label,
        "label_source": source,
        "review_status": "auto_checked" if label != "uncertain" else "needs_review",
    }
    row.update(extra)
    return row


def build_pairs(run1_path: str, run2_path: str, output_dir: str, negatives_per_positive: int = 2, force: bool = False) -> dict[str, Any]:
    run1_raw, run2_raw = read_jsonl(run1_path), read_jsonl(run2_path)
    errors: list[str] = []
    for tag, rows in (("run1", run1_raw), ("run2", run2_raw)):
        seen = set()
        for raw in rows:
            where = f"{tag}:{raw.get('_source_line')}"
            errors.extend(validate_node(raw, where))
            identity = (raw.get("paper_id"), raw.get("node_id"))
            if identity in seen:
                errors.append(f"{where}: duplicate paper_id/node_id {identity}")
            seen.add(identity)
    fatal = [item for item in errors if "lacks paragraph_anchor" not in item and "lacks section_id" not in item]
    if fatal:
        raise ValueError("input validation failed:\n" + "\n".join(fatal[:100]))

    run1, run2 = [normalize_node(row) for row in run1_raw], [normalize_node(row) for row in run2_raw]
    groups1: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    groups2: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    review: list[dict[str, Any]] = []
    valid1: list[dict[str, Any]] = []
    valid2: list[dict[str, Any]] = []

    for tag, rows, groups, valid in (("run1", run1, groups1, valid1), ("run2", run2, groups2, valid2)):
        for row in rows:
            key_value = row.get("paragraph_anchor") if row["node_level"] == "C" else row.get("section_id")
            if not key_value:
                review.append({**row, "source_run": tag, "reason": "missing_pairing_key", "label": "uncertain"})
                continue
            groups[(row["paper_id"], row["node_level"], str(key_value))].append(row)
            valid.append(row)

    positives: list[dict[str, Any]] = []
    positive_ids: set[tuple[str, str]] = set()
    for key in sorted(set(groups1) | set(groups2)):
        lefts, rights = groups1.get(key, []), groups2.get(key, [])
        if len(lefts) == 1 and len(rights) == 1:
            left, right = lefts[0], rights[0]
            source = "same_anchor_two_runs" if key[1] == "C" else "same_section_two_runs"
            positives.append(pair_record(left, right, "equivalent", source, pairing_key=key[2]))
            positive_ids.add((left["node_id"], right["node_id"]))
        elif lefts or rights:
            review.append({
                "paper_id": key[0], "node_level": key[1], "pairing_key": key[2],
                "run1_node_ids": [row["node_id"] for row in lefts],
                "run2_node_ids": [row["node_id"] for row in rights],
                "label": "uncertain", "review_status": "needs_review",
                "reason": "pairing_key_not_one_to_one",
            })

    by_scope1: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_scope2: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in valid1:
        by_scope1[(row["paper_id"], row["node_level"])].append(row)
    for row in valid2:
        by_scope2[(row["paper_id"], row["node_level"])].append(row)

    negatives: list[dict[str, Any]] = []
    target_by_scope = Counter((row["paper_id"], row["node_level"]) for row in positives)
    for scope in sorted(set(by_scope1) & set(by_scope2)):
        candidates = []
        for left in by_scope1[scope]:
            for right in by_scope2[scope]:
                if (left["node_id"], right["node_id"]) in positive_ids:
                    continue
                left_key = left.get("paragraph_anchor") if scope[1] == "C" else left.get("section_id")
                right_key = right.get("paragraph_anchor") if scope[1] == "C" else right.get("section_id")
                if left_key == right_key:
                    continue
                similarity = lexical_similarity(left["text"], right["text"])
                same_section = bool(left.get("section_id") and left.get("section_id") == right.get("section_id"))
                candidates.append((similarity, same_section, left, right))
        wanted = max(1, target_by_scope[scope] * negatives_per_positive)
        # Mix low-risk ordinary negatives with lexically hard and structural neighbours.
        ordinary = sorted(candidates, key=lambda item: (item[0], item[2]["node_id"], item[3]["node_id"]))
        hard = sorted(candidates, key=lambda item: (-item[0], item[2]["node_id"], item[3]["node_id"]))
        structural = [item for item in hard if item[1]]
        chosen: list[tuple[float, bool, dict[str, Any], dict[str, Any], str]] = []
        buckets = ((ordinary, "ordinary_negative"), (hard, "hard_negative_candidate"), (structural, "structural_neighbour_negative"))
        per_bucket = max(1, math.ceil(wanted / len(buckets)))
        used = set()
        for bucket, source in buckets:
            for similarity, same_section, left, right in bucket:
                identity = (left["node_id"], right["node_id"])
                if identity in used:
                    continue
                used.add(identity)
                chosen.append((similarity, same_section, left, right, source))
                if sum(1 for item in chosen if item[4] == source) >= per_bucket:
                    break
        for similarity, same_section, left, right, source in chosen[:wanted]:
            negatives.append(pair_record(left, right, "different", source, lexical_similarity=round(similarity, 6), same_section=same_section))

    pairs = sorted(positives + negatives, key=lambda row: (row["paper_id"], row["node_level"], row["pair_id"]))
    out = Path(output_dir)
    if (out / "build_manifest.json").exists() and not force:
        raise FileExistsError(f"{out} is already frozen; use --force only after intentional review")
    write_jsonl(out / "pairs.jsonl", pairs)
    write_jsonl(out / "review_pool.jsonl", review)
    manifest = {
        "created_at": utc_now(), "run1": str(Path(run1_path).resolve()), "run2": str(Path(run2_path).resolve()),
        "run1_sha256": sha256_file(run1_path), "run2_sha256": sha256_file(run2_path),
        "counts": {"run1_nodes": len(run1), "run2_nodes": len(run2), "positives": len(positives), "negatives": len(negatives), "review_pool": len(review)},
        "papers": sorted({row["paper_id"] for row in pairs}), "validation_warnings": errors,
        "pairs_sha256": sha256_file(out / "pairs.jsonl"), "review_pool_sha256": sha256_file(out / "review_pool.jsonl"),
    }
    write_json(out / "build_manifest.json", manifest)
    return manifest


def split_pairs(pairs_path: str, output_dir: str, seed: int, train_papers: int | None, val_papers: int | None, test_papers: int | None, force: bool = False) -> dict[str, Any]:
    rows = [row for row in read_jsonl(pairs_path) if row.get("label") in LABEL_TO_INT]
    papers = sorted({str(row["paper_id"]) for row in rows})
    if len(papers) < 3:
        raise ValueError("at least three papers are required for leakage-safe train/validation/test splits")
    requested = (train_papers, val_papers, test_papers)
    if all(value is not None for value in requested):
        if sum(int(value) for value in requested) != len(papers):
            raise ValueError(f"requested paper counts {requested} do not sum to available papers ({len(papers)})")
        counts = tuple(int(value) for value in requested)
    else:
        test_count = max(1, round(len(papers) / 6))
        val_count = max(1, round(len(papers) / 6))
        train_count = len(papers) - val_count - test_count
        counts = (train_count, val_count, test_count)
    rng = random.Random(seed)
    rng.shuffle(papers)
    train_count, val_count, _ = counts
    assignments = {
        "train": sorted(papers[:train_count]),
        "val": sorted(papers[train_count : train_count + val_count]),
        "test": sorted(papers[train_count + val_count :]),
    }
    out = Path(output_dir)
    if (out / "split_manifest.json").exists() and not force:
        raise FileExistsError(f"{out} is already frozen; refusing to resplit")
    row_counts = {}
    for split, split_papers in assignments.items():
        selected = [{key: value for key, value in row.items() if not key.startswith("_")} for row in rows if row["paper_id"] in split_papers]
        row_counts[split] = write_jsonl(out / f"{split}.jsonl", selected)
    intersections = {
        "train_val": sorted(set(assignments["train"]) & set(assignments["val"])),
        "train_test": sorted(set(assignments["train"]) & set(assignments["test"])),
        "val_test": sorted(set(assignments["val"]) & set(assignments["test"])),
    }
    if any(intersections.values()):
        raise AssertionError(f"paper leakage detected: {intersections}")
    manifest = {
        "created_at": utc_now(), "seed": seed, "source": str(Path(pairs_path).resolve()), "source_sha256": sha256_file(pairs_path),
        "paper_assignments": assignments, "paper_intersections": intersections, "row_counts": row_counts,
    }
    for split in assignments:
        manifest[f"{split}_sha256"] = sha256_file(out / f"{split}.jsonl")
    write_json(out / "split_manifest.json", manifest)
    return manifest


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    output = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2
        for index in order[start:end]:
            output[index] = average
        start = end
    return output


def binary_metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, float | int]:
    if not labels or len(labels) != len(scores) or set(labels) - {0, 1}:
        raise ValueError("metrics require equal-length, non-empty binary labels and scores")
    predictions = [int(score >= threshold) for score in scores]
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denominator) if denominator else 0.0
    positives, negatives = sum(labels), len(labels) - sum(labels)
    rank_values = ranks(scores)
    auroc = ((sum(rank for rank, label in zip(rank_values, labels) if label == 1) - positives * (positives + 1) / 2) / (positives * negatives)) if positives and negatives else 0.0
    ranked = sorted(zip(scores, labels), reverse=True)
    seen_positive = 0
    precision_sum = 0.0
    for index, (_, label) in enumerate(ranked, 1):
        if label:
            seen_positive += 1
            precision_sum += seen_positive / index
    average_precision = precision_sum / positives if positives else 0.0
    return {
        "n": len(labels), "threshold": threshold, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / len(labels), "precision": precision, "recall": recall, "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2, "f1": f1, "mcc": mcc, "auroc": auroc, "average_precision": average_precision,
    }


def prediction_arrays(path: str) -> tuple[list[dict[str, Any]], list[int], list[float]]:
    rows = read_jsonl(path)
    usable = [row for row in rows if row.get("label") in LABEL_TO_INT and isinstance(row.get("probability"), (int, float))]
    return usable, [LABEL_TO_INT[row["label"]] for row in usable], [float(row["probability"]) for row in usable]


def tune_threshold(predictions_path: str, output_path: str, metric: str = "f1") -> dict[str, Any]:
    rows, labels, scores = prediction_arrays(predictions_path)
    if not rows:
        raise ValueError("no labeled prediction rows")
    candidates = sorted({0.0, 0.5, 1.0, *scores})
    evaluations = [binary_metrics(labels, scores, value) for value in candidates]
    if metric not in evaluations[0]:
        raise ValueError(f"unsupported threshold metric: {metric}")
    best = max(evaluations, key=lambda item: (float(item[metric]), float(item["mcc"]), -abs(float(item["threshold"]) - 0.5)))
    result = {
        "created_at": utc_now(), "source_predictions": str(Path(predictions_path).resolve()), "source_sha256": sha256_file(predictions_path),
        "selection_split": "validation", "selection_metric": metric, "threshold": best["threshold"], "metrics": best,
        "sensitivity": [binary_metrics(labels, scores, round(value, 2)) for value in [index / 20 for index in range(21)]],
    }
    write_json(output_path, result)
    return result


def evaluate(predictions_path: str, threshold_path: str, output_path: str, freeze: bool = False) -> dict[str, Any]:
    output = Path(output_path)
    lock = output.with_suffix(output.suffix + ".lock.json")
    if freeze and (output.exists() or lock.exists()):
        raise FileExistsError(f"frozen test output already exists: {output} or {lock}")
    threshold_doc = json.loads(Path(threshold_path).read_text(encoding="utf-8"))
    rows, labels, scores = prediction_arrays(predictions_path)
    metrics = binary_metrics(labels, scores, float(threshold_doc["threshold"]))
    deltas = [abs(float(row["symmetry_delta"])) for row in rows if isinstance(row.get("symmetry_delta"), (int, float))]
    result = {
        "created_at": utc_now(), "predictions": str(Path(predictions_path).resolve()), "predictions_sha256": sha256_file(predictions_path),
        "threshold_file": str(Path(threshold_path).resolve()), "threshold_sha256": sha256_file(threshold_path), "metrics": metrics,
        "symmetry": {"n": len(deltas), "mean_absolute_delta": sum(deltas) / len(deltas) if deltas else None, "max_absolute_delta": max(deltas) if deltas else None},
    }
    write_json(output, result, force=not freeze)
    if freeze:
        write_json(lock, {"frozen_at": utc_now(), "output_sha256": sha256_file(output), "inputs": {"predictions_sha256": sha256_file(predictions_path), "threshold_sha256": sha256_file(threshold_path)}}, force=False)
    return result


def full_pairs(human_path: str, generated_path: str, output_path: str) -> dict[str, Any]:
    human_raw, generated_raw = read_jsonl(human_path), read_jsonl(generated_path)
    errors = []
    for tag, rows in (("human", human_raw), ("generated", generated_raw)):
        for row in rows:
            errors.extend(validate_node(row, f"{tag}:{row.get('_source_line')}"))
    if errors:
        raise ValueError("input validation failed:\n" + "\n".join(errors[:100]))
    human, generated = [normalize_node(row) for row in human_raw], [normalize_node(row) for row in generated_raw]
    by_scope_h: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_scope_g: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in human:
        by_scope_h[(row["paper_id"], row["node_level"])].append(row)
    for row in generated:
        by_scope_g[(row["paper_id"], row["node_level"])].append(row)
    rows = []
    for scope in sorted(set(by_scope_h) & set(by_scope_g)):
        for left in sorted(by_scope_h[scope], key=lambda row: row["node_id"]):
            for right in sorted(by_scope_g[scope], key=lambda row: row["node_id"]):
                row = {
                    "pair_id": stable_id(scope[0], left["node_id"], right["node_id"]), "paper_id": scope[0], "node_level": scope[1],
                    "human_node_id": left["node_id"], "generated_node_id": right["node_id"], "node_id_1": left["node_id"], "node_id_2": right["node_id"],
                    "claim_1": left["text"], "claim_2": right["text"],
                }
                for key in ("generation_condition", "model", "repetition"):
                    if key in right:
                        row[key] = right[key]
                rows.append(row)
    write_jsonl(output_path, rows)
    return {"human_nodes": len(human), "generated_nodes": len(generated), "candidate_pairs": len(rows), "output_sha256": sha256_file(output_path)}


def create_mapping(predictions_path: str, threshold_path: str, output_dir: str) -> dict[str, Any]:
    rows = read_jsonl(predictions_path)
    threshold = float(json.loads(Path(threshold_path).read_text(encoding="utf-8"))["threshold"])
    labeled = []
    matched = []
    for row in rows:
        probability = float(row["probability"])
        clean = {key: value for key, value in row.items() if not key.startswith("_")}
        clean["predicted_label"] = "equivalent" if probability >= threshold else "different"
        clean["threshold"] = threshold
        labeled.append(clean)
        if probability >= threshold:
            matched.append(clean)
    best_by_generated: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in labeled:
        generated_id = str(row.get("generated_node_id", row.get("node_id_2")))
        key = (str(row["paper_id"]), str(row["node_level"]), generated_id)
        if key not in best_by_generated or float(row["probability"]) > float(best_by_generated[key]["probability"]):
            best_by_generated[key] = row
    best_rows = []
    unmatched = []
    for row in sorted(best_by_generated.values(), key=lambda item: (item["paper_id"], item["node_level"], str(item.get("generated_node_id", item.get("node_id_2"))))):
        best_rows.append(row)
        if float(row["probability"]) < threshold:
            unmatched.append(row)
    out = Path(output_dir)
    write_jsonl(out / "thresholded_pairs.jsonl", labeled)
    write_jsonl(out / "matched_pairs.jsonl", matched)
    write_jsonl(out / "best_match_per_generated_node.jsonl", best_rows)
    write_jsonl(out / "unmatched_generated_nodes.jsonl", unmatched)
    summary = {"threshold": threshold, "all_pairs": len(labeled), "matched_pairs": len(matched), "generated_nodes": len(best_rows), "unmatched_generated_nodes": len(unmatched)}
    write_json(out / "mapping_summary.json", summary)
    return summary


def build_manifest(root: str, output_path: str) -> dict[str, Any]:
    base = Path(root).resolve()
    output = Path(output_path).resolve()
    files = []
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.resolve() == output or any(part in {".venv", ".testvenv", "__pycache__", ".git", ".pytest_cache"} for part in path.parts):
            continue
        files.append({"path": str(path.relative_to(base)).replace(os.sep, "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    result = {
        "created_at": utc_now(), "root": str(base), "python": sys.version, "platform": platform.platform(),
        "environment": {key: value for key, value in os.environ.items() if key in {"CUDA_VISIBLE_DEVICES", "HF_HOME", "TRANSFORMERS_CACHE"}},
        "files": files,
    }
    write_json(output, result)
    return result

