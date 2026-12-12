# Reproducing ReasoningBank with DeepSeek-Flash

This folder documents how the baseline in the report was reproduced.

## Code state

The baseline runs the public ReasoningBank code at upstream commit `ed80611` with the six patches in [`patches/`](patches/). The patches are included in this repository's `WebArena/` and `third_party/` folders. The prompts, self-judge input, extraction logic, top-1 retrieval rule and benchmark scoring rules follow the upstream implementation. The fuzzy-match grader uses the DeepSeek backend with request logging and bounded retries.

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
| Initial task lists | [`task_sets.json`](task_sets.json) lists 106 Reddit tasks (21 intent templates), 187 Shopping tasks (48 templates) and 88 GitLab tasks from whole templates (22 templates) |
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

## Presentation results and available artifacts

[`presentation_results.json`](presentation_results.json) contains the final presentation's baseline comparison and four-method aggregates. Its final comparison uses 105 Reddit, 162 Shopping and 85 GitLab tasks. The report's provenance appendix describes where the earlier run summary differs.

The public release includes method modules, prompts, baseline patches, initial task lists and presentation aggregates. The host-specific episode harness, cached run inputs, exact final comparison task lists, trajectories and per-task outputs are unavailable in the release.
