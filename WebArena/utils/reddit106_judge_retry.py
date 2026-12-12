"""Run up to two extra calls on the same saved judge input (PLAN Revision 1)."""
import hashlib
import json
import os
import time
import uuid
from functools import wraps
from pathlib import Path

from openai import APIError
from utils.reddit106_evidence import record


class JudgeRetriesExhausted(RuntimeError):
    pass


class InvalidJudgeOutput(ValueError):
    pass


def judge_call(role, payload, call):
    evidence = Path(os.environ["RB_REDDIT106_EVIDENCE"]) / "judge-inputs"
    evidence.mkdir(exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    digest = hashlib.sha256(raw).hexdigest()
    path = evidence / (uuid.uuid4().hex + ".json")
    path.write_bytes(raw)
    for attempt in range(1, 4):
        frozen = path.read_bytes()
        if hashlib.sha256(frozen).hexdigest() != digest:
            raise RuntimeError("Stored judge input changed before replay")
        record("judge_call", role=role, attempt=attempt, input_file=path.name, input_sha256=digest)
        try:
            result = call(json.loads(frozen))
        except (AssertionError, APIError, InvalidJudgeOutput) as exc:
            record("judge_failure", role=role, attempt=attempt, error=type(exc).__name__, input_sha256=digest)
            if attempt == 3:
                raise JudgeRetriesExhausted(role) from exc
            if isinstance(exc, APIError):
                seconds = (5, 20)[attempt - 1]
                record("judge_backoff", role=role, seconds=seconds, attempt=attempt)
                time.sleep(seconds)
        else:
            return result


def retry_fuzzy(fn):
    @wraps(fn)
    def invoke(pred, reference, question):
        payload = dict(pred=pred, reference=reference, question=question)
        return judge_call("benchmark_fuzzy_judge", payload, lambda frozen: fn(**frozen))
    return invoke


def retry_self(evaluator, data, model, version):
    def evaluate(frozen):
        result = evaluator(frozen, model, version)
        verdict = result[0]
        status = verdict.get("status") if isinstance(verdict, dict) else None
        if not isinstance(status, str) or status.lower() not in {"success", "failure"}:
            raise InvalidJudgeOutput("Self-judge omitted a valid status")
        return result
    return judge_call("self_judge", data, evaluate)
