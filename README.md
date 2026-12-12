# Facts over Verdicts: Rethinking Experience Memory for LLM Agents

When agents misjudge their own success, experience memory hurts. We replace self-judged lessons with verifiable interface facts, which outperforms ReasoningBank on WebArena without any judge.

This repository contains the code and method design for our final report (Data Mining independent study, New York University, Fall 2026). It builds on the public [ReasoningBank](https://github.com/google-research/reasoning-bank) release (ICLR 2026) and keeps its git history and Apache-2.0 license.

## The idea

ReasoningBank's memory is subjective. After every attempt the agent's own LLM judge decides whether the task succeeded, and the extractor writes a *success insight* or a *failure reflection* accordingly. When we ran the public code with a different backbone (DeepSeek-Flash) on WebArena, memory made the agent worse. The judge never sees the page after the final action, so on Reddit 61 of 64 real successes were stored as failure reflections, and invented causes spread to later tasks.

We tried two fixes.

| Method | What memory stores | Judge | Read path |
|---|---|---|---|
| ReasoningBank | success insights and failure reflections | LLM judge, sees the trajectory without its final page | top-1 by query embedding, once per task |
| **RB-V** (v1) | success notes with the executed procedure, and certified failure lessons only | LLM judge that sees the final page | selector picks one of the top 5, or NONE |
| **RB-V2** (v2) | interface facts (trap, requirement, control), each checked against the step log | none | facts for the current page, at every step, no LLM call |

RB-V shows that verified verdicts help only where success can be read off the page. RB-V2 removes verdicts from memory and stores what the website did instead.

<p align="center"><img src="assets/rbv2_method.png" width="100%" alt="RB-V2"></p>

## Repository layout

| Path | Contents |
|---|---|
| [`methods/rbv/`](methods/rbv/) | RB-V memory operations (`rbv_memory.py`) and the patch that wires them into `WebArena/run.py` |
| [`methods/rbv2/`](methods/rbv2/) | RB-V2 step log, fact extraction, evidence check, masking and page-matched display (`rbv2.py`), with the frozen prompts (`PROMPTS.md`) |
| [`docs/METHOD_RBV.md`](docs/METHOD_RBV.md), [`docs/METHOD_RBV2.md`](docs/METHOD_RBV2.md) | Method descriptions |
| [`WebArena/`](WebArena/) | ReasoningBank's WebArena pipeline with our changes for the reproduction: DeepSeek-Flash and embedding clients, request and usage logging, retry handling and protocol checks |
| [`third_party/webarena/`](third_party/webarena/) | The vendored WebArena harness from the upstream release, with our evaluator fixes |
| `SWE-Bench/`, `main.py` | Unchanged from the upstream release |

Experiment logs, trajectories, run evidence and host-specific orchestration scripts are not included.

## Setup

Follow the upstream instructions for BrowserGym, the WebArena Docker sites and the task configs; they are kept in this repository's history (`git show ed80611:README.md`). Then set:

```bash
export DEEPSEEK_API_KEY=...            # actor, judge, selector and fact extractor
export RB_EMBEDDING_API=...            # embedding backend for ReasoningBank and RB-V retrieval (see WebArena/utils/embedding_client.py)
export PYTHONPATH="$(pwd)/third_party:$(pwd)/WebArena:$PYTHONPATH"
```

Both methods are libraries. In our runs, an episode harness that is not included here called their write path after each episode and their read path before (RB-V) or during (RB-V2) the next one. `methods/rbv/rbv-integration.patch` adds `rbv_memory.py` to `WebArena/` and turns off ReasoningBank's own retrieval in `run.py` when `RB_ARM=RB-V`, so that the note chosen by RB-V's selector is the only memory in the prompt. The RB-V2 entry points are listed in [`docs/METHOD_RBV2.md`](docs/METHOD_RBV2.md#using-the-module).

## Acknowledgements and license

This work builds on ReasoningBank by Ouyang et al. (Google Research), released under the Apache License 2.0 (see [`LICENSE`](LICENSE)). The upstream commits are preserved; our changes are in the commits that follow `ed80611`. WebArena and BrowserGym are used through their public releases.

```bibtex
@misc{zhang2026factsoververdicts,
  title  = {Facts over Verdicts: Rethinking Experience Memory for LLM Agents},
  author = {Zhang, Zhizhe},
  year   = {2026},
  note   = {Final report, Data Mining (independent study), New York University}
}

@inproceedings{ouyang2026reasoningbank,
  title     = {ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory},
  author    = {Ouyang, Siru and others},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```
