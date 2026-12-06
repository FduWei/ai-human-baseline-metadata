from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any

from .core import LABEL_TO_INT, read_jsonl, sha256_file, utc_now, write_json, write_jsonl


def _imports():
    try:
        import numpy as np
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError("model commands require packages from requirements.lock and a compatible PyTorch build") from exc
    return np, torch, DataLoader, Dataset, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def seed_everything(seed: int, np: Any, torch: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(model_id: str, revision: str | None, max_length: int):
    np, torch, DataLoader, Dataset, AutoModel, AutoTokenizer, scheduler = _imports()
    kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    model = AutoModel.from_pretrained(model_id, num_labels=1, **kwargs)
    tokenizer.model_max_length = max_length
    return (np, torch, DataLoader, Dataset, scheduler), tokenizer, model


def model_metadata(model: Any, model_id: str, revision: str | None) -> dict[str, Any]:
    return {
        "model_id": model_id, "requested_revision": revision,
        "resolved_commit_hash": getattr(model.config, "_commit_hash", None),
        "model_type": getattr(model.config, "model_type", None),
        "architectures": getattr(model.config, "architectures", None),
    }


def predict(model_id: str, revision: str | None, input_path: str, output_path: str, batch_size: int, max_length: int, symmetric: bool) -> dict[str, Any]:
    bundle, tokenizer, model = load_model(model_id, revision, max_length)
    np, torch, DataLoader, _, _ = bundle
    rows = read_jsonl(input_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    actual_batch_size = batch_size
    oom_reductions = 0

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        nonlocal actual_batch_size, oom_reductions
        while True:
            values = []
            try:
                loader = DataLoader(pairs, batch_size=actual_batch_size, shuffle=False)
                with torch.inference_mode():
                    for batch in loader:
                        left, right = list(batch[0]), list(batch[1])
                        encoded = tokenizer(left, right, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                        encoded = {key: value.to(device) for key, value in encoded.items()}
                        logits = model(**encoded).logits.reshape(-1)
                        values.extend(torch.sigmoid(logits.float()).cpu().tolist())
                return values
            except torch.OutOfMemoryError:
                if device.type != "cuda" or actual_batch_size <= 1:
                    raise
                actual_batch_size = max(1, actual_batch_size // 2)
                oom_reductions += 1
                values.clear()
                torch.cuda.empty_cache()

    forward = score_pairs([(str(row["claim_1"]), str(row["claim_2"])) for row in rows])
    reverse = score_pairs([(str(row["claim_2"]), str(row["claim_1"])) for row in rows]) if symmetric else None
    output_rows = []
    for index, row in enumerate(rows):
        clean = {key: value for key, value in row.items() if not key.startswith("_")}
        clean["score_forward"] = forward[index]
        if reverse is not None:
            clean["score_reverse"] = reverse[index]
            clean["symmetry_delta"] = forward[index] - reverse[index]
            clean["probability"] = (forward[index] + reverse[index]) / 2
        else:
            clean["probability"] = forward[index]
        output_rows.append(clean)
    write_jsonl(output_path, output_rows)
    metadata = {
        "created_at": utc_now(), "input": str(Path(input_path).resolve()), "input_sha256": sha256_file(input_path),
        "output_sha256": sha256_file(output_path), "rows": len(rows), "symmetric": symmetric, "device": str(device),
        "requested_batch_size": batch_size, "actual_batch_size": actual_batch_size, "oom_reductions": oom_reductions,
        **model_metadata(model, model_id, revision),
    }
    write_json(str(output_path) + ".metadata.json", metadata)
    return metadata


def train(model_id: str, revision: str | None, train_path: str, validation_path: str, output_dir: str, epochs: int, batch_size: int, grad_accum: int, learning_rate: float, max_length: int, seed: int) -> dict[str, Any]:
    bundle, tokenizer, model = load_model(model_id, revision, max_length)
    np, torch, DataLoader, Dataset, get_scheduler = bundle
    seed_everything(seed, np, torch)
    train_rows = [row for row in read_jsonl(train_path) if row.get("label") in LABEL_TO_INT]
    val_rows = [row for row in read_jsonl(validation_path) if row.get("label") in LABEL_TO_INT]
    if not train_rows or not val_rows:
        raise ValueError("train and validation files must contain labeled binary examples")

    class PairDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]]):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, index: int):
            row = self.rows[index]
            return row["claim_1"], row["claim_2"], float(LABEL_TO_INT[row["label"]])

    def collate(batch):
        left, right, labels = zip(*batch)
        encoded = tokenizer(list(left), list(right), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        encoded["labels_binary"] = torch.tensor(labels, dtype=torch.float32)
        return encoded

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(PairDataset(train_rows), batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collate)
    val_loader = DataLoader(PairDataset(val_rows), batch_size=batch_size, shuffle=False, collate_fn=collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_updates = updates_per_epoch * epochs
    schedule = get_scheduler(optimizer, num_warmup_steps=max(1, int(total_updates * 0.1)), num_training_steps=total_updates)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logs = []
    best_val = float("inf")
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for batch_index, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels_binary").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(**inputs).logits.reshape(-1)
                loss = loss_fn(logits.float(), labels) / grad_accum
            loss.backward()
            total_loss += float(loss.item()) * grad_accum
            if batch_index % grad_accum == 0 or batch_index == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            for batch in val_loader:
                labels = batch.pop("labels_binary").to(device)
                inputs = {key: value.to(device) for key, value in batch.items()}
                logits = model(**inputs).logits.reshape(-1)
                validation_loss += float(loss_fn(logits.float(), labels).item())
        record = {"epoch": epoch, "global_step": global_step, "train_loss": total_loss / len(train_loader), "validation_loss": validation_loss / len(val_loader), "learning_rate": schedule.get_last_lr()[0], "timestamp": utc_now()}
        logs.append(record)
        write_jsonl(out / "training_log.jsonl", logs)
        model.save_pretrained(out / "last", safe_serialization=True)
        tokenizer.save_pretrained(out / "last")
        if record["validation_loss"] < best_val:
            best_val = record["validation_loss"]
            model.save_pretrained(out / "best", safe_serialization=True)
            tokenizer.save_pretrained(out / "best")
    metadata = {
        "created_at": utc_now(), "seed": seed, "epochs": epochs, "micro_batch_size": batch_size, "gradient_accumulation": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "gradient_checkpointing": bool(getattr(model, "is_gradient_checkpointing", False)),
        "learning_rate": learning_rate, "max_length": max_length, "train_sha256": sha256_file(train_path), "validation_sha256": sha256_file(validation_path),
        "best_validation_loss": best_val, "device": str(device), **model_metadata(model, model_id, revision),
    }
    write_json(out / "training_metadata.json", metadata)
    return metadata

