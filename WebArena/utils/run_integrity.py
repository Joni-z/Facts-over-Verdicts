"""Fail-closed checks between trajectory, self-judgment and memory stages."""

import json
import math
import gzip
import pickle
import re
from pathlib import Path


def validate_summary(result_dir: str | Path) -> dict:
    path = Path(result_dir) / "summary_info.json"
    summary = json.loads(path.read_text())
    if summary.get("err_msg"):
        raise RuntimeError(f"Trajectory contains an execution error; inspect {path}")
    if not (summary.get("terminated") is True or summary.get("truncated") is True):
        raise RuntimeError(f"Trajectory has no terminal/truncated record: {path}")
    reward = summary.get("cum_reward")
    if not isinstance(reward, (int, float)) or not math.isfinite(reward):
        raise ValueError(f"Invalid benchmark reward in {path}")
    n_steps = summary.get("n_steps")
    if type(n_steps) is not int or n_steps < 0:
        raise ValueError(f"Invalid trajectory length in {path}")
    step_files = {p.name: p for p in Path(result_dir).glob("step_*.pkl.gz")
                  if re.fullmatch(r"step_\d+\.pkl\.gz", p.name)}
    expected = {f"step_{i}.pkl.gz" for i in range(n_steps + 1)}
    if set(step_files) != expected:
        raise RuntimeError(f"Saved trajectory is incomplete or has extra steps: {result_dir}")
    # These are trusted local BrowserGym artifacts, not downloaded pickles.
    for i in range(n_steps + 1):
        try:
            with gzip.open(step_files[f"step_{i}.pkl.gz"], "rb") as stream:
                step = pickle.load(stream)
        except Exception:
            raise RuntimeError(f"Unreadable trajectory step {i}: {result_dir}") from None
        if step.step != i:
            raise RuntimeError(f"Trajectory step identity mismatch: {result_dir}")
    if bool(step.terminated) != summary.get("terminated") or bool(step.truncated) != summary.get("truncated"):
        raise RuntimeError(f"Final saved step disagrees with terminal summary: {result_dir}")
    return summary


def parse_self_judgment(status: str) -> bool:
    if not isinstance(status, str) or status.strip().lower() not in {"success", "failure"}:
        raise ValueError("Self-judge must return an explicit success or failure status")
    return status.strip().lower() == "success"


def require_boolean_judgment(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("Missing or invalid self-judgment; do not induce failure memory")
    return value


def reject_task_in_bank(path: str | Path, task_id: str) -> None:
    path = Path(path)
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip() and str(json.loads(line).get("task_id")) == str(task_id):
                raise ValueError(f"Task {task_id} already exists in memory; use a fresh run")


def require_empty_directory(path: str | Path) -> Path:
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Refusing to reuse nonempty run directory: {path}")
    return path


def atomic_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)
