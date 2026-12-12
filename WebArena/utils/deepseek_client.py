"""Explicit DeepSeek routing and prompt-free token accounting."""

import json
import os
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from openai import OpenAI
from utils.evaluation_log import begin_model_call, write_event


def record_usage(provider: str, model: str, role: str, response: Any, decoding: dict | None = None) -> None:
    """Record billing metadata only; never log credentials, prompts or answers."""
    usage = response.usage
    if usage is None:
        raise RuntimeError("API response omitted usage; cannot account for this call")
    path = Path(os.environ.get("RB_API_USAGE_LOG", str(Path(__file__).resolve().parents[2] / "deploy/api-usage.jsonl")))
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        "returned_model": getattr(response, "model", None),
        "response_id": getattr(response, "id", None),
        "role": role,
        "run_id": os.environ.get("RB_RUN_ID"),
        "task_id": os.environ.get("RB_TASK_ID"),
        "request_id": getattr(response, "_request_id", None),
        "usage": usage.model_dump(),
        "decoding": decoding,
    }
    if getattr(response, "choices", None):
        record["finish_reason"] = response.choices[0].finish_reason
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


class DeepSeekClient:
    def __init__(self, model_name: str = "deepseek-flash", role: str = "auxiliary", max_tokens: int | None = None) -> None:
        self.model_name = model_name
        self.role = role
        # Ignore generic OPENAI_BASE_URL: the two credentials have separate routes.
        self.client = OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url="https://api.deepseek.com",
            timeout=90.0,
            max_retries=1,
        )
        # Match each upstream call site: actor 65,536; fuzzy judge 768;
        # self-judge/extractor leave the provider's output limit unspecified.
        self.max_tokens = max_tokens

    def chat(self, messages: list[dict], json_mode: bool = False, temperature: float = 0.0) -> tuple[str, Any]:
        effort = os.environ.get("RB_DEEPSEEK_REASONING_EFFORT", "none")
        if effort != "none":
            raise ValueError("Paper decoding requires RB_DEEPSEEK_REASONING_EFFORT=none; thinking mode ignores temperature")
        options: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "extra_body": {"thinking": {"type": "disabled"}},
            "temperature": temperature,
        }
        if self.max_tokens is not None:
            options["max_tokens"] = self.max_tokens
        if json_mode:
            options["response_format"] = {"type": "json_object"}
        audit_call = (begin_model_call(self.role, options)
                      if self.role in {"self_judge", "benchmark_fuzzy_judge"} else None)
        try:
            response = self.client.chat.completions.create(**options)
        except BaseException as error:
            if audit_call:
                write_event("llm_error", call_id=audit_call, role=self.role,
                            error_type=type(error).__name__, status_code=getattr(error, "status_code", None))
            raise
        if audit_call:
            write_event("llm_response", call_id=audit_call, role=self.role,
                        response=response.model_dump(mode="json"), request_id=getattr(response, "_request_id", None))
        record_usage("deepseek", self.model_name, self.role, response,
                     decoding={"temperature": temperature, "thinking": "disabled",
                               "max_tokens": self.max_tokens})
        if not response.choices or response.choices[0].finish_reason != "stop":
            raise RuntimeError("DeepSeek response was truncated or did not finish normally")
        # Keep the original visible thought/action prompt contract. Hidden
        # reasoning is accounted for, but is not inserted into memory content.
        text = response.choices[0].message.content
        if not text or not text.strip():
            raise RuntimeError("DeepSeek returned no visible content; check output-token limit")
        return text, response

    def one_step_chat(self, text: str, system_msg: str | None = None, json_mode: bool = False, temperature: float = 0.0) -> tuple[str, Any]:
        messages = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": text})
        return self.chat(messages, json_mode=json_mode, temperature=temperature)
