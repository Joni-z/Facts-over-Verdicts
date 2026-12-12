"""Read sealed vectors by exact input text. Candidate IDs come from the live bank."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_vectors(directory):
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (manifest["commit"], manifest["model"], manifest["task_type"], manifest["dimensions"]) != (
            "ed80611788292ea739f1effd31f16c53823b8a0d", "gemini-embedding-001", "RETRIEVAL_DOCUMENT", 3072):
        raise ValueError("Unexpected embedding cache provenance")
    vectors = {}
    for kind in ("raw", "prefixed"):
        name = kind + ".jsonl"
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["files"][name]["sha256"]:
            raise ValueError("Embedding cache hash mismatch for " + name)
        lines = raw.splitlines()
        if len(lines) != 106 or len(lines) != manifest["files"][name]["rows"]:
            raise ValueError("Incomplete embedding cache")
        for line in lines:
            row = json.loads(line)
            text = row["text"]
            if row["kind"] != kind or text in vectors or len(row["embedding"]) != 3072:
                raise ValueError("Invalid embedding cache row")
            vectors[text] = row["embedding"]
    return vectors


def lookup(directory, text):
    return torch.tensor([load_vectors(directory)[text]], dtype=torch.float32)
