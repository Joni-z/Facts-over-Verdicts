"""Append per-attempt evidence without changing the agent's decisions."""
import hashlib
import json
import os
import time
from pathlib import Path


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def record(event, **fields):
    directory = os.environ.get("RB_REDDIT106_EVIDENCE")
    if not directory:
        return
    path = Path(directory) / "events.jsonl"
    with path.open("a") as out:
        out.write(json.dumps(dict(event=event, unix_time=time.time(), task=os.environ.get("RB_TASK_ID"),
                                  arm=os.environ.get("RB_ARM"), step=os.environ.get("RB_REDDIT106_STEP"), **fields)) + "\n")
