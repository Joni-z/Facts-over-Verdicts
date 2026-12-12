# Facts over Verdicts: Rethinking Experience Memory for LLM Agents

When ReasoningBank misjudges whether an attempt succeeded, that mistake can stay in memory and affect later tasks. Instead of storing self-judged lessons, we record observations checked against the browser step log. In the WebArena comparison from our final presentation, RB-V2 scored higher than ReasoningBank on three sites without using a self-judge in its memory pipeline.

This repository contains the code for Zhizhe Zhang's final project report of the same title (DATS-SHU-200 Data Mining, New York University, Fall 2026).

## What is ours and what is existing work

Our code builds on the public [ReasoningBank](https://github.com/google-research/reasoning-bank) release by Ouyang et al. (ICLR 2026), keeping its git history and Apache-2.0 license intact. Commits up to `ed80611` come from the upstream authors, and every commit after that is ours.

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

After each attempt, ReasoningBank uses an LLM judge to label the outcome and writes either a *success insight* or a *failure reflection* to memory. When we reproduced this setup on DeepSeek-Flash, success rates dropped from 64.2% to 60.4% on 106 Reddit tasks and from 52.9% to 50.3% on 187 Shopping tasks. Its judge never sees the page after the final action. On Reddit, 61 of 64 real successes ended up stored as failure reflections, and an invented cause from task 609 later surfaced on other tasks.

To work around this, we tested two approaches.

| Method | What memory stores | Judge | Read path |
|---|---|---|---|
| ReasoningBank (baseline) | success insights and failure reflections | LLM judge, sees the trajectory without its final page | top-1 by query embedding, once per task |
| **RB-V** (ours) | success notes with the executed procedure, and certified failure lessons only | LLM judge that sees the final page | selector picks one of the top 5, or NONE |
| **RB-V2** (ours) | interface facts (trap, requirement, control), each checked against the step log | none | facts for the current page, at every step, no LLM call |

RB-V saw larger gains on task types where its success notes were more accurate, while RB-V2 drops memory verdicts and records how the website responded instead. All methods are scored independently by the WebArena grader.

<p align="center"><img src="assets/rbv2_method.png" width="100%" alt="RB-V2"></p>

## Results in the final presentation

The table below lists tasks solved on the comparison sets from slides 5 and 7 of the December 10, 2026 presentation.

| Site | Tasks | No memory | ReasoningBank | RB-V | RB-V2 |
|---|---:|---:|---:|---:|---:|
| Reddit | 105 | 67 | 63 | 72 | 72 |
| Shopping | 162 | 90 | 82 | 88 | 94 |
| GitLab | 85 | 39 | 37 | 39 | 40 |
| **Overall** | **352** | **196** | **182** | **199** | **206** |

Weighting all 352 tasks equally, RB-V2 scored 6.8 percentage points above ReasoningBank, 2.0 above RB-V, and 2.8 above no memory. These numbers come from one run per method on DeepSeek-Flash. Because the presentation reports aggregate counts, the table does not establish paired statistical significance.

Presentation aggregates and source deck details are recorded in the [results JSON](reproduction/presentation_results.json), and the [task lists](reproduction/task_sets.json) contain the 106 Reddit, 187 Shopping, and 88 GitLab tasks selected before the four-method comparison. This release does not include the final comparison task lists or their per-task outcomes.

## Running

1. Follow [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) to set up BrowserGym, the WebArena Docker sites, and the task configs.
2. Export the environment variables from [`reproduction/README.md`](reproduction/README.md) (at least `DEEPSEEK_API_KEY`) and add the vendored harness to your Python path:
   ```bash
   export PYTHONPATH="$(pwd)/third_party:$(pwd)/WebArena:$PYTHONPATH"
   ```
3. For the baseline and no-memory runs, use the upstream pipeline in `WebArena/` (`run.py`, `pipeline_memory.py`) with or without a memory path; the settings and task lists are in [`reproduction/`](reproduction/).
4. Running RB-V requires applying [`methods/rbv/rbv-integration.patch`](methods/rbv/rbv-integration.patch), which adds `rbv_memory.py` to `WebArena/` and turns off ReasoningBank's own retrieval when `RB_ARM=RB-V`. Details are in [`docs/METHOD_RBV.md`](docs/METHOD_RBV.md).
5. To use RB-V2, call the write path in [`methods/rbv2/rbv2.py`](methods/rbv2/rbv2.py) after each episode and its read path at each step, using the entry points listed in [`docs/METHOD_RBV2.md`](docs/METHOD_RBV2.md#using-the-module).

Both methods are provided as libraries. In our experiments, a host-specific episode harness drove the runs, restored the site before each episode, and saved the outputs. That harness, the trajectories, and the run logs are not included.

## License and citation

This project follows the upstream release under Apache License 2.0 (see [`LICENSE`](LICENSE)). WebArena and BrowserGym are used via their public releases.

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
