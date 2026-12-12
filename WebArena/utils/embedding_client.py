"""Explicit embedding backends with separate provenance and no fallback."""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import google.auth
from google import genai
from google.genai.types import EmbedContentConfig, HttpOptions
from openai import OpenAI

MODEL = "gemini-embedding-001"
OPENAI_MODEL = "text-embedding-3-large"
DIMENSIONS = 3072
TASK_TYPE = "RETRIEVAL_DOCUMENT"  # Both query forms in the initial release.


def embedding_backend() -> str:
    backend = os.environ.get("RB_EMBEDDING_API", "vertex_ai")
    if backend not in {"vertex_ai", "gemini_developer", "openai"}:
        raise ValueError("RB_EMBEDDING_API must be vertex_ai, gemini_developer or openai")
    return backend


def embedding_spec() -> dict:
    backend = embedding_backend()
    return {"provider": backend, "model": OPENAI_MODEL if backend == "openai" else MODEL,
            "dimensions": DIMENSIONS, "task_type": None if backend == "openai" else TASK_TYPE}


def credential_status() -> dict[str, bool]:
    if embedding_backend() == "openai":
        return {"openai_api_key_present": bool(os.environ.get("OPENAI_API_KEY"))}
    if embedding_backend() == "gemini_developer":
        return {"gemini_api_key_present": bool(os.environ.get("GEMINI_API_KEY"))}
    credentials = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    path = Path(credentials) if credentials else Path.home() / ".config/gcloud/application_default_credentials.json"
    return {"project_configured": bool(os.environ.get("GOOGLE_CLOUD_PROJECT")),
            "local_adc_present": path.is_file()}


def require_embedding_config() -> None:
    spec = embedding_spec()
    provider = "openai" if spec["provider"] == "openai" else "gemini"
    if (os.environ.get("RB_EMBEDDING_PROVIDER", provider) != provider
            or os.environ.get("RB_EMBEDDING_MODEL", spec["model"]) != spec["model"]):
        raise ValueError("Embedding provider/model does not match the selected backend; no fallback is allowed")
    if not all(credential_status().values()):
        if embedding_backend() == "openai":
            raise RuntimeError("Configure OPENAI_API_KEY for text-embedding-3-large; no Google/DeepSeek fallback")
        if embedding_backend() == "gemini_developer":
            raise RuntimeError("Configure GEMINI_API_KEY for Gemini Developer API; no OpenAI fallback")
        raise RuntimeError("Configure GOOGLE_CLOUD_PROJECT and Vertex AI application default credentials for gemini-embedding-001; no OpenAI fallback")


def embed_texts(texts: list[str]) -> list[list[float]]:
    require_embedding_config()
    if embedding_backend() != "openai":
        return gemini_embeddings(texts)
    vectors = []
    # Never inherit a DeepSeek-compatible gateway or a different provider's key.
    with OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url="https://api.openai.com/v1",
                timeout=60, max_retries=2) as client:
        for text in texts:
            response = client.embeddings.create(model=OPENAI_MODEL, input=text,
                                                dimensions=DIMENSIONS, encoding_format="float")
            path = Path(os.environ.get("RB_API_USAGE_LOG", str(Path(__file__).resolve().parents[2] / "deploy/api-usage.jsonl")))
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {"time": datetime.now(timezone.utc).isoformat(), "provider": "openai",
                      "model": OPENAI_MODEL, "returned_model": response.model,
                      "dimensions": DIMENSIONS, "role": "retrieval_embedding",
                      "run_id": os.environ.get("RB_RUN_ID"), "task_id": os.environ.get("RB_TASK_ID"),
                      "usage": response.usage.model_dump() if response.usage else None}
            with path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            if response.model != OPENAI_MODEL or len(response.data) != 1:
                raise ValueError("OpenAI embedding model or response count differs from the request")
            values = response.data[0].embedding
            if len(values) != DIMENSIONS or not all(math.isfinite(v) for v in values) or not any(values):
                raise ValueError("OpenAI embedding has invalid dimensions or values")
            vectors.append(values)
    return vectors


def gemini_embeddings(texts: list[str]) -> list[list[float]]:
    require_embedding_config()
    backend = embedding_backend()
    if backend == "openai":
        raise ValueError("Google embedding function cannot use the selected OpenAI backend")
    if backend == "gemini_developer":
        # Explicitly ignore Vertex/project flags and a different GOOGLE_API_KEY.
        client_args = {"vertexai": False, "api_key": os.environ["GEMINI_API_KEY"],
                       "http_options": HttpOptions(api_version="v1beta", timeout=60000)}
    else:
        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        client_args = {"vertexai": True, "credentials": credentials,
                       "project": os.environ["GOOGLE_CLOUD_PROJECT"],
                       "location": os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
                       "http_options": HttpOptions(api_version="v1", timeout=60000)}
    vectors = []
    with genai.Client(**client_args) as client:
        # Keep the same one-text request boundaries on both Google APIs.
        for text in texts:
            response = client.models.embed_content(
                model=MODEL, contents=text,
                config=EmbedContentConfig(task_type=TASK_TYPE, output_dimensionality=DIMENSIONS),
            )
            embeddings = response.embeddings or []
            statistics = embeddings[0].statistics if len(embeddings) == 1 else None
            path = Path(os.environ.get("RB_API_USAGE_LOG", str(Path(__file__).resolve().parents[2] / "deploy/api-usage.jsonl")))
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {"time": datetime.now(timezone.utc).isoformat(), "provider": backend,
                      "model": MODEL, "role": "retrieval_embedding",
                      "run_id": os.environ.get("RB_RUN_ID"), "task_id": os.environ.get("RB_TASK_ID"),
                      "statistics": statistics.model_dump() if statistics else None,
                      "metadata": response.metadata.model_dump() if response.metadata else None}
            with path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            if len(embeddings) != 1 or len(embeddings[0].values or []) != DIMENSIONS:
                raise ValueError("Google embedding has an unexpected shape")
            values = embeddings[0].values
            if not all(math.isfinite(v) for v in values) or not any(values):
                raise ValueError("Google embedding contains invalid values")
            if statistics and statistics.truncated:
                raise ValueError("Google truncated the query; retrieval is not valid")
            vectors.append(values)
    return vectors
