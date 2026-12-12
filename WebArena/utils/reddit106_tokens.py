"""Offline, pinned Google tokenizer for the upstream actor's prompt budget."""
import hashlib
import importlib.metadata
import os
from types import SimpleNamespace
from unittest.mock import patch
from functools import cache
from pathlib import Path
from utils.reddit106_evidence import record


@cache
def tokenizer():
    from google.genai import local_tokenizer
    from google.genai import _local_tokenizer_loader as loader
    if importlib.metadata.version("google-genai") != "1.72.0":
        raise ValueError("Unexpected Google SDK version")
    name = "gemini-2.5-flash"
    config = loader._TOKENIZERS[loader.get_tokenizer_name(name)]
    expected = "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c"
    directory = Path(os.environ["RB_REDDIT106_TOKENIZER_DIR"])
    model = directory / "vertexai_tokenizer_model" / hashlib.sha1(config.model_url.encode()).hexdigest()
    if config.model_hash != expected or hashlib.sha256(model.read_bytes()).hexdigest() != expected:
        raise ValueError("Missing or mismatched local Google tokenizer model")
    # The pinned SDK consults loader.tempfile only while opening its model.
    with patch.object(loader, "tempfile", SimpleNamespace(gettempdir=lambda: str(directory))):
        return local_tokenizer.LocalTokenizer(name)


def count(text):
    return tokenizer().count_tokens(contents=[text]).total_tokens


def set_step(step):
    os.environ["RB_REDDIT106_STEP"] = str(step)


def logged_shrink(shrink):
    from functools import wraps
    @wraps(shrink)
    def run(prompt):
        if not os.environ.get("RB_REDDIT106_EVIDENCE"):
            return shrink(prompt)
        before = count(prompt.prompt)
        result = shrink(prompt)
        record("shrink", before=before, after=count(prompt.prompt), limit=126000)
        return result
    return run
