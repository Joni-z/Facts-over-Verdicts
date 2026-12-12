# Reproducing ReasoningBank with DeepSeek-Flash

This folder documents how the baseline in the report was reproduced.

## Code state

The baseline runs the public ReasoningBank code at upstream commit `ed80611` with the six patches in [`patches/`](patches/). The patches are already applied in this repository's `WebArena/` and `third_party/` folders, so `git diff ed80611 HEAD -- WebArena third_party` shows exactly what they change. None of them changes a prompt, the judge's input, the extraction logic, top-1 retrieval or the grader.

| Patch | Purpose |
|---|---|
| `01-provider.patch` | Adds a DeepSeek client (`utils/deepseek_transport.py`) for the actor, judge, extractor and fuzzy-match grader |
| `02-precomputed-embeddings.patch` | Reads cached `gemini-embedding-001` vectors of the task texts (`utils/precomputed_reddit.py`) instead of calling the embedding API during a run |
| `03-logging.patch` | Records every model request, reply and token usage (`utils/reddit106_evidence.py`) |
| `04-exclude-current-task.patch` | Removes the current task from its own retrieval candidates |
| `05-judge-only-retry.patch` | Retries a malformed judge reply up to twice on the same saved input (`utils/reddit106_judge_retry.py`) |
| `06-local-token-count.patch` | Counts prompt tokens with a pinned local tokenizer for the actor's prompt budget (`utils/reddit106_tokens.py`) |

## Settings

| Component | Setting |
|---|---|
| Benchmark | WebArena through BrowserGym 0.14.1, self-hosted site containers |
| Tasks | [`task_sets.json`](task_sets.json): Reddit 106 tasks (21 intent templates), Shopping 187 (48 templates), GitLab 88-task subset of whole templates (22 templates) |
| LLM roles | `deepseek-flash`, thinking disabled, as actor, judge, extractor and fuzzy-match grader |
| Temperatures | Actor 0.7, judge 0, extractor 1.0, fuzzy-match grader 0 (the public code's values) |
| Retrieval | `gemini-embedding-001`, 3072 dimensions, cosine similarity, top-1 earlier task |
| Episode | At most 30 steps; one run per method; ascending task ID; empty bank at the start of each run |
| Site state | Restored to a fixed snapshot and verified before every episode |
| Failures | Infrastructure faults are retried up to twice; a task that still fails is excluded for all methods |

## Environment variables

| Variable | Meaning |
|---|---|
| `DEEPSEEK_API_KEY` | API key for all LLM roles |
| `RB_REDDIT106_CACHE` | Folder with the cached embedding vectors (patch 02) |
| `RB_REDDIT106_EVIDENCE` | Folder where request logs and judge inputs are written (patches 03 and 05) |
| `RB_REDDIT106_TOKENIZER_DIR` | Folder with the pinned tokenizer files (patch 06) |
| `RB_TASK_ID`, `RB_ARM` | Labels written into the request log |

BrowserGym, the WebArena Docker sites and the task config files are set up as in the upstream instructions, kept in [`docs/UPSTREAM_README.md`](../docs/UPSTREAM_README.md).

## What is not in this repository

The per-episode harness that restored site state, interleaved the methods and sealed each episode's outputs was specific to our hosts and is not included. Trajectories, model request logs and per-task outcomes are not included either. The report's appendix lists the run-record values.
