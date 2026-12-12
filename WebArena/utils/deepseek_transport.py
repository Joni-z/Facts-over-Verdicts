"""Adapt the authors' generate_content calls to DeepSeek chat completions."""
import os
from types import SimpleNamespace

from openai import OpenAI
from utils.reddit106_evidence import record, sha256
from utils.reddit106_judge_retry import InvalidJudgeOutput


class DeepSeekTransport:
    def __init__(self, role):
        self.role = role
        self.models = self
        self.client = None

    def generate_content(self, *, model, contents, config):
        if self.client is None:
            self.client = OpenAI(base_url="https://api.deepseek.com",
                                 api_key=os.environ["DEEPSEEK_API_KEY"], timeout=90.0,
                                 max_retries=1 if self.role == "actor" else 0)
        if not isinstance(contents, str):
            raise TypeError("Expected the upstream text prompt")
        messages = []
        if config.system_instruction is not None:
            messages.append({"role": "system", "content": config.system_instruction})
        messages.append({"role": "user", "content": contents})
        options = dict(model="deepseek-flash", messages=messages, temperature=config.temperature,
                       extra_body={"thinking": {"type": "disabled"}})
        if config.max_output_tokens is not None:
            options["max_tokens"] = config.max_output_tokens
        if self.role == "actor":
            from utils.reddit106_tokens import count
            record("actor_prompt_count", local_tokens=count(contents), contents_sha256=sha256(contents))
        record("model_request", role=self.role, model=options["model"], temperature=options["temperature"],
               max_tokens=options.get("max_tokens"), thinking="disabled", contents_sha256=sha256(contents),
               system_sha256=sha256(config.system_instruction) if config.system_instruction is not None else None)
        reply = self.client.chat.completions.create(**options)
        record("model_response", role=self.role, returned_model=reply.model, id=reply.id,
               usage=reply.usage.model_dump() if reply.usage else None,
               finish_reason=reply.choices[0].finish_reason if reply.choices else None)
        invalid = InvalidJudgeOutput if self.role in {"self_judge", "benchmark_fuzzy_judge"} else RuntimeError
        finish = reply.choices[0].finish_reason if reply.choices else None
        content = reply.choices[0].message.content if reply.choices else None
        no_text = not content or not content.strip()
        if self.role == "actor" and (finish != "stop" or no_text):
            record("actor_parser_repair", non_stop=finish != "stop", empty_text=no_text,
                   finish_reason=finish, returned_text_sha256=sha256(content or ""))
            # The unmodified upstream parser handles this as an invalid reply.
            return SimpleNamespace(text="")
        if not reply.choices or reply.choices[0].finish_reason != "stop":
            raise invalid("DeepSeek completion did not finish normally")
        text = reply.choices[0].message.content
        if not text or not text.strip():
            raise invalid("DeepSeek completion had no visible text")
        return SimpleNamespace(text=text)
