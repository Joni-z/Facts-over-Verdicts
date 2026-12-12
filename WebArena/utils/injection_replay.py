"""Read a frozen memory intervention and identify exactly what reached the actor."""
import hashlib
import json
import re
from pathlib import Path


def load_table(path):
    data = Path(path).read_bytes()
    rows = {}
    for line in data.splitlines():
        row = json.loads(line)
        task = row["task_id"]
        source = row["source_task_id"]
        if type(task) is not int or task < 0 or task in rows or (
            source is not None and type(source) is not int
        ) or row["level"] not in {"L1", "L2", "L3", "L4"} or not isinstance(row["injected_memory"], str):
            raise ValueError(f"Invalid/duplicate replay entry in {path}")
        rows[task] = row
    if len({r["level"] for r in rows.values()}) != 1:
        raise ValueError("Expected one nonempty level per replay table")
    return rows, hashlib.sha256(data).hexdigest()


def replay_info(table, fingerprint, task_name):
    match = re.fullmatch(r"webarena\.(\d+)", task_name)
    if not match or int(match[1]) not in table:
        raise ValueError(f"Missing replay entry for {task_name}")
    row = table[int(match[1])]
    source = row["source_task_id"]
    return dict(enabled=True, mode="replay", level=row["level"], table_sha256=fingerprint,
                source_task_id=source, selected_task_ids=[] if source is None else [str(source)],
                injected_memory=row["injected_memory"])
