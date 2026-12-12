"""Replayable evaluation evidence; enabled only by RB_EVAL_LOG_DIR.

Records existing inputs/results without a second browser read or model request.
An I/O failure is an execution error, never a substitute benchmark score.
"""

from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps, lru_cache
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

_validation = ContextVar("evaluation_validation", default=None)
_last_call = ContextVar("evaluation_last_model_call", default=None)
_sequence = itertools.count(1)


def enabled() -> bool:
    return bool(os.environ.get("RB_EVAL_LOG_DIR"))


def _root() -> Path:
    root = Path(os.environ["RB_EVAL_LOG_DIR"])
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_event(event: str, **payload: object) -> None:
    if not enabled():
        return
    record = {
        "schema_version": 1, "event_id": uuid4().hex,
        "time": datetime.now(timezone.utc).isoformat(), "event": event,
        "run_id": os.environ.get("RB_RUN_ID"), "task_id": os.environ.get("RB_TASK_ID"),
        "pid": os.getpid(), **(_validation.get() or {}), **payload,
    }
    data = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    fd = os.open(_root() / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(data)


def store_text(text: str) -> dict:
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    relative = Path("blobs") / f"{digest}.txt.gz"
    path = _root() / relative
    path.parent.mkdir(mode=0o700, exist_ok=True)
    if not path.exists():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(gzip.compress(data, mtime=0))
    return {"path": str(relative), "sha256": digest, "bytes": len(data), "characters": len(text), "encoding": "utf-8", "compression": "gzip"}


def record_html(raw: str, decoded: str, **metadata: object) -> None:
    if enabled():
        write_event("html_input", raw=store_text(raw), decoded=store_text(decoded), **metadata)


def begin_model_call(role: str, request: dict) -> str | None:
    if not enabled():
        return None
    call_id = uuid4().hex
    _last_call.set(call_id)
    write_event("llm_request", call_id=call_id, provider="deepseek", role=role,
                request=request, request_sha256=canonical_sha256(request), runtime_modules=runtime_modules())
    return call_id


def current_model_call() -> str | None:
    return _last_call.get()


@lru_cache(maxsize=1)
def runtime_modules() -> dict:
    names = ("webarena.evaluation_harness.evaluators", "webarena.evaluation_harness.helper_functions",
             "browsergym.webarena.task", "browsergym.core.env", "utils.deepseek_client",
             "utils.evaluation_log", "autoeval.evaluator", "autoeval.prompts")
    result = {}
    for name in names:
        path = getattr(sys.modules.get(name), "__file__", None)
        if path:
            file = Path(path).resolve()
            result[name] = {"path": str(file), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    return result


def logged_validation(function):
    @wraps(function)
    def wrapper(self, trajectory, config_file, page, client):
        if not enabled():
            return function(self, trajectory, config_file, page, client)
        token = _validation.set({"validation_id": uuid4().hex, "validation_index": next(_sequence)})
        call_token = _last_call.set(None)
        try:
            config_bytes = Path(config_file).read_bytes()
            last_action = trajectory[-1] if trajectory else {}
            write_event("validation_start", config_file=str(config_file),
                        config=json.loads(config_bytes), config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                        page_url=page.url, answer=last_action.get("answer"),
                        runtime_modules=runtime_modules())
            score = function(self, trajectory, config_file, page, client)
            write_event("validation_end", score=score, page_url=page.url)
            return score
        except BaseException as error:
            write_event("validation_error", error_type=type(error).__name__)
            raise
        finally:
            _last_call.reset(call_token)
            _validation.reset(token)
    return wrapper
