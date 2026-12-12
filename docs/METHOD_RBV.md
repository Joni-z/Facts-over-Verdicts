# RB-V: verify before you remember

RB-V keeps ReasoningBank's loop (retrieve, act, judge, extract) and changes four things. The implementation is [`methods/rbv/rbv_memory.py`](../methods/rbv/rbv_memory.py). [`methods/rbv/rbv-integration.patch`](../methods/rbv/rbv-integration.patch) wires it into `WebArena/run.py`.

![RB-V](../assets/rbv_method.png)

1. **The judge sees the last page.** ReasoningBank's public code drops the observation produced by the final action. BrowserGym also ends an episode as soon as the task succeeds, so the judge sees a successful attempt as unfinished. `judge_input` passes the page after the final action to the unchanged evaluator prompt.
2. **Certify, then store.** If the attempt is judged a success, RB-V stores a success note: the extracted items plus the procedure the agent actually executed (its last 15 actions). A failure lesson is written only when failure is certain from what the agent itself can observe: it used all 30 actions without answering, or the final page is outside the site (`episode_ending`, `write_kind`). Every other attempt writes nothing.
3. **The selector may answer NONE.** Retrieval ranks earlier tasks that stored a note by query-embedding similarity and keeps the top five (`rank`). One LLM call picks the note whose earlier task asks for the same kind of operation with the same success criterion, or answers NONE (`selector_request`, `parse_selector`). On NONE the actor prompt is byte-identical to the no-memory prompt.
4. **Successes first.** Selection runs first over success notes and falls back to failure lessons only when no success note fits (`select_note`).

The selector and failure-lesson prompts are the module constants `SELECTOR` and `FAILURE`.
