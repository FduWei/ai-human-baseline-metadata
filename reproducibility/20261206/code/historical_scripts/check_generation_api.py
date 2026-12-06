"""Read-only availability probe for the formal generation models.

Only model ids and HTTP status are printed; credentials are never printed.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


def probe(prefix: str, key_name: str, base_name: str, default_base: str) -> None:
    key = os.environ.get(key_name)
    base = os.environ.get(base_name, default_base).rstrip("/")
    if not key:
        print(json.dumps({"provider": prefix, "status": "missing_key", "key_name": key_name}))
        return
    request = urllib.request.Request(
        base + "/models",
        headers={"Authorization": f"Bearer {key}", "User-Agent": "claim-matching-model-probe/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
            ids = sorted(str(item.get("id")) for item in payload.get("data", []) if item.get("id"))
            relevant = [model for model in ids if any(token in model.lower() for token in ("gpt-6", "gpt-5.6", "deepseek-v4"))]
            print(json.dumps({"provider": prefix, "status": response.status, "base": base, "model_count": len(ids), "relevant_models": relevant}, ensure_ascii=False))
    except urllib.error.HTTPError as exc:
        body = exc.read(500).decode("utf-8", errors="replace")
        print(json.dumps({"provider": prefix, "status": exc.code, "base": base, "error": body}, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"provider": prefix, "status": "error", "base": base, "error": str(exc)}, ensure_ascii=False))


if __name__ == "__main__":
    probe("openai", "OPENAI_API_KEY", "OPENAI_BASE_URL", "https://api.openai.com/v1")
    probe("deepseek", "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
