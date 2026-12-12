"""Check the declared reproduction before any paid model request."""

import hashlib
from importlib.metadata import version
import importlib.resources
import json
import os
from pathlib import Path

from utils.embedding_client import require_embedding_config, embedding_backend, embedding_spec
from utils.browser_actions import execution_profile

PROTOCOL = "reasoningbank-paper-v3-deepseek-openai-browser-fix"
RAW_TASKS_SHA256 = "7b50386fd69163dbc05d615d834df4c6ed2c35596e97a1b10d17451c02537652"


def protocol_snapshot() -> dict:
    return {
        "id": PROTOCOL,
        "paper": "arXiv:2509.25140v2 (2026-03-16), Appendix A.2/B.1",
        "prompt_reference_commit": "1f334c1",
        "explicit_exception": "DeepSeek for actor, self-judge, extractor and reference-answer LLM judge",
        "embedding_model_exception": ("OpenAI text-embedding-3-large replaces gemini-embedding-001; no task_type API parameter; retrieval equivalence untested"
                                      if embedding_backend() == "openai" else None),
        "embedding_interface_exception": ("Gemini Developer API instead of Vertex AI; cross-API vector parity untested"
                                          if embedding_backend() == "gemini_developer" else None),
        "temperatures": {"actor": 0.7, "self_judge": 0.0, "memory_extraction": 1.0, "benchmark_judge": 0.0},
        "output_limits": {"actor": 65536, "self_judge": "provider_default", "memory_extraction": "provider_default", "benchmark_judge": 768},
        "max_steps": 30, "action_format_retries": 4,
        "action_execution": execution_profile(),
        "environment_exception": "Focus before fill and5000ms action timeout; corrected execution condition, not the historical formal50-v2 environment",
        "browser_compatibility": "Retry reference validation at most twice only for Page.content navigation-race errors; wait DOMContentLoaded, then250ms; no action replay or score substitution",
        "retrieval": {**embedding_spec(), "similarity": "cosine", "top_k_experiences": 1,
                      "query_format": "initial-release-instruct-v1"},
        "self_judge_evidence": "query, numbered actions, full final page state, final response",
        "memory_extraction_evidence": "query and think/action trajectory; success/failure selects prompt",
        "memory_storage": "append-only title/description/content objects; fresh bank per run",
        "memory_injection": "title/content only, Appendix A.2 system instruction",
        "benchmark_data_reference": "libwebarena 0.0.4; exact paper data checksum not published",
        "raw_tasks_sha256": RAW_TASKS_SHA256,
        "versions": {name: version(name) for name in ("libwebarena", "browsergym-webarena", "browsergym-experiments", "playwright", "google-genai", "openai")},
        "task_order": "explicit manifest order; default ascending ID; paper order/seed not specified",
    }


def validate_paper_run(model: str, memory_mode: str, task_ids: list[int], config_dir: Path) -> dict:
    if model != "deepseek-flash" or memory_mode not in {"reasoningbank", "no_memory"}:
        raise ValueError("This reproduction supports DeepSeek with ReasoningBank or No Memory only")
    if os.environ.get("RB_DEEPSEEK_REASONING_EFFORT", "none") != "none":
        raise ValueError("Paper temperatures require DeepSeek non-thinking mode")
    if os.environ.get("RB_BENCHMARK_JUDGE_MODEL") != model:
        raise ValueError("Set the declared DeepSeek benchmark judge before running")
    # Use the same resource lookup as BrowserGym, rather than a second assumed source.
    import webarena
    raw = importlib.resources.files(webarena).joinpath("test.raw.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != RAW_TASKS_SHA256:
        raise ValueError("BrowserGym task source differs from the pinned reference annotations")
    text = raw.decode()
    for name in ("GITLAB", "REDDIT", "SHOPPING", "SHOPPING_ADMIN", "WIKIPEDIA", "MAP"):
        text = text.replace(f"__{name}__", os.environ[name])
    tasks = {task["task_id"]: task for task in json.loads(text)}
    for tid in task_ids:
        expected = tasks[tid]
        if expected["sites"] != ["shopping"] or json.loads((config_dir / f"{tid}.json").read_text()) != expected:
            raise ValueError(f"Task {tid} differs from the Shopping benchmark loaded by BrowserGym")
    if memory_mode == "reasoningbank":
        require_embedding_config()
    return protocol_snapshot()
