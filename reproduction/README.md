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
| Task sets | [Baseline input IDs](task_sets.json) cover 106 Reddit and 187 Shopping tasks. The separate four-method cohorts are given below. |
| LLM roles | The `deepseek-flash` API alias with thinking disabled serves the actor, judge, extractor, RB-V selector and fuzzy-match grader. DeepSeek documented the V4.1-Flash-1017 mapping. The alias alone does not identify an immutable build per request. [Provider release](https://api-docs.deepseek.com/news/news261017/) |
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

## Results and available artifacts

[The results file](presentation_results.json) identifies the source presentation by SHA-256. The baseline reproduction uses 106 Reddit and 187 Shopping tasks. The four-method comparison uses 105 Reddit, 162 Shopping and 85 GitLab tasks. Each task contributes equally to the combined score.

The Shopping RB-V2 count and the four GitLab counts were reconstructed when the presentation was prepared. For each of these cells, exactly one integer count at the stated denominator rounds to the displayed whole-percent rate. All site counts sum to the reported method totals. The release provides the baseline input IDs, prompts, patches and aggregate results. Final task IDs, joint outcomes, per-method run dates and the four-arm ordering on GitLab are unavailable. Only the two-site baseline reproduction carries paired test results.
