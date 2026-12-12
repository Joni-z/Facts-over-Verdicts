# Facts over Verdicts: Rethinking Experience Memory for LLM Agents

ReasoningBank's memory can carry a mistaken self-judgment into later tasks. We replaced self-judged lessons with observations checked against the browser step log. In the final presentation's WebArena comparison, RB-V2 outscored ReasoningBank on three sites without a self-judge in its memory pipeline.

This repository holds the source code for the final project report of the same title (DATS-SHU-200 Data Mining, New York University, Fall 2026) by Zhizhe Zhang.

## What is ours and what is existing work

This repository is built on the public [ReasoningBank](https://github.com/google-research/reasoning-bank) release by Ouyang et al. (ICLR 2026). Its git history and Apache-2.0 license are kept. Everything up to commit `ed80611` is the upstream authors' work; every later commit is ours.

| Path | Origin | Contents |
|---|---|---|
| [`methods/rbv/`](methods/rbv/) | **Ours** | RB-V: a judge that sees the final page, certified writes, a selector that may answer NONE |
| [`methods/rbv2/`](methods/rbv2/) | **Ours** | RB-V2: step log, fact extraction, evidence check, masking and page-matched display, with the frozen prompts |
| [`reproduction/`](reproduction/) | **Ours** | The six patches used to run the baseline with DeepSeek-Flash, the settings and the task lists |
| [`docs/METHOD_RBV.md`](docs/METHOD_RBV.md), [`docs/METHOD_RBV2.md`](docs/METHOD_RBV2.md) | **Ours** | Method descriptions |
| `WebArena/`, `third_party/webarena/` | Upstream, with our six patches applied | ReasoningBank's WebArena pipeline and vendored harness. `git diff ed80611 HEAD -- WebArena third_party` shows our changes: 12 files modified, 5 added |
| `SWE-Bench/`, `third_party/src/`, `main.py`, `assets/method.png`, `assets/reasoningbank.png` | Upstream, unchanged | |
| [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) | Upstream | The original README with the setup instructions |

## The idea

After each attempt ReasoningBank's LLM judge labels the outcome, and the extractor writes a *success insight* or a *failure reflection*. In our DeepSeek-Flash reproduction, success rates fell from 64.2% to 60.4% on 106 Reddit tasks and from 52.9% to 50.3% on 187 Shopping tasks. The judge misses the page after the final action. On Reddit the memory bank stored 61 of 64 real successes as failure reflections, and an invented cause from task 609 reached later tasks.

We tried two fixes.

| Method | What memory stores | Judge | Read path |
|---|---|---|---|
| ReasoningBank (baseline) | success insights and failure reflections | LLM judge, sees the trajectory without its final page | top-1 by query embedding, once per task |
| **RB-V** (ours) | success notes with the executed procedure, and certified failure lessons only | LLM judge that sees the final page | selector picks one of the top 5, or NONE |
| **RB-V2** (ours) | interface facts (trap, requirement, control), each checked against the step log | none | facts for the current page, at every step, no LLM call |

RB-V gained more on the task types where its success notes were more accurate. RB-V2 dispenses with memory verdicts and records how the website responded. The WebArena grader scores all methods independently.

<p align="center"><img src="assets/rbv2_method.png" width="100%" alt="RB-V2"></p>

## Results in the final presentation

Tasks solved on the comparison sets reported in the December 10, 2026 presentation, slides 5 and 7.

| Site | Tasks | No memory | ReasoningBank | RB-V | RB-V2 |
|---|---:|---:|---:|---:|---:|
| Reddit | 105 | 67 | 63 | 72 | 72 |
| Shopping | 162 | 90 | 82 | 88 | 94 |
| GitLab | 85 | 39 | 37 | 39 | 40 |
| **Overall** | **352** | **196** | **182** | **199** | **206** |

Across the 352 tasks, RB-V2 scored 6.8 percentage points above ReasoningBank, 2.0 above RB-V and 2.8 above no memory. Each task carries equal weight. The results describe one run per method on DeepSeek-Flash. The presentation reports aggregate counts, so the table does not establish paired statistical significance.

The [results JSON](reproduction/presentation_results.json) records the presentation aggregates and identifies the source deck. The [task lists](reproduction/task_sets.json) cover the 106 Reddit, 187 Shopping and 88 GitLab tasks selected before the four-method comparison. The release provides neither the final comparison task lists nor their per-task outcomes.

## Running

1. Set up BrowserGym, the WebArena Docker sites and the task configs as in [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md).
2. Set the environment variables listed in [`reproduction/README.md`](reproduction/README.md), at least `DEEPSEEK_API_KEY`, and put the vendored harness on the path:
   ```bash
   export PYTHONPATH="$(pwd)/third_party:$(pwd)/WebArena:$PYTHONPATH"
   ```
3. Baseline and no memory: run the upstream pipeline in `WebArena/` (`run.py`, `pipeline_memory.py`) with or without a memory path. Settings and task lists are in [`reproduction/`](reproduction/).
4. RB-V: apply [`methods/rbv/rbv-integration.patch`](methods/rbv/rbv-integration.patch), which adds `rbv_memory.py` to `WebArena/` and turns off ReasoningBank's own retrieval when `RB_ARM=RB-V`. See [`docs/METHOD_RBV.md`](docs/METHOD_RBV.md).
5. RB-V2: [`methods/rbv2/rbv2.py`](methods/rbv2/rbv2.py) is a library. Call its write path after each episode and its read path at each step. The entry points are listed in [`docs/METHOD_RBV2.md`](docs/METHOD_RBV2.md#using-the-module).

Both methods are libraries. In our runs, an episode harness specific to our hosts called them, restored the site before each episode and stored the outputs. That harness, the trajectories and the run logs are not included.

## License and citation

Apache License 2.0, as in the upstream release (see [`LICENSE`](LICENSE)). WebArena and BrowserGym are used through their public releases.

```bibtex
@misc{zhang2026factsoververdicts,
  title  = {Facts over Verdicts: Rethinking Experience Memory for LLM Agents},
  author = {Zhang, Zhizhe},
  year   = {2026},
  note   = {Final project report, DATS-SHU-200 Data Mining, New York University}
}

@inproceedings{ouyang2026reasoningbank,
  title     = {ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory},
  author    = {Ouyang, Siru and Yan, Jun and Hsu, I-Hung and Chen, Yanfei and Jiang, Ke and Wang, Zifeng and Han, Rujun and Le, Long T. and Daruki, Samira and Tang, Xiangru and Tirumalashetty, Vishy and Lee, George and Rofouei, Mahsan and Lin, Hangfei and Han, Jiawei and Lee, Chen-Yu and Pfister, Tomas},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```
