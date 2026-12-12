# RB-V2: remember what the site did (revision 4a)

![RB-V2](../assets/rbv2_method.png)

The frozen agent stores observations about website controls across tasks. Its actor receives previous evidence when it revisits the kind of page where that evidence arose. The official evaluator scores the episode independently. The implementation is [`methods/rbv2/rbv2.py`](../methods/rbv2/rbv2.py) and the frozen prompt texts are in [`methods/rbv2/PROMPTS.md`](../methods/rbv2/PROMPTS.md).

## From an action to a fact

1. **Record the transition.** For each browser action, record the page key, title, action and observed result. A result can be a page change, a same-page update, no change, an error or an exit from the site. Same-page updates retain up to two changed accessibility-tree lines. Suppress completion messages. The only episode flags describe using all 30 actions or ending off-site.
2. **Propose up to three facts.** The extractor receives the source query and the transition log. A proposal names a trap, requirement or surprising control behavior, cites steps, lists entities and may supply a gloss of at most 25 words. Only a flagged trap can have an untested alternative, at most 20 words, naming a visible control. The published prompt is the authority for wording.
3. **Admit on evidence.** Evaluate cited instances individually. A trap can involve no change, leaving the site, subsequent failure to progress, or the final steps of a flagged episode. A requirement needs site-provided validation, alert or status text. A control needs observable page behavior. Framework exceptions, waits, scrolls and actions on absent elements provide no admissible evidence. The body is rendered from the chosen logged transition.
4. **Mask the target.** Replace names listed by the extractor with typed placeholders, typed and selected values with generic placeholders, and opaque identifiers with a generic ID. Keep query keys while removing their values. A quoted source-query string or three consecutive source-query words can veto a component. Revision 4a checks the body, gloss and alternative separately. A failing annotation drops out while a verified body can survive. Glosses and alternatives have additional quotation, control-name and visibility checks.

## When a fact appears

A page key uses the URL path with numeric and opaque segments masked. A path position becomes a slot after five distinct values in the same path family in earlier experience. Index earlier facts by their source page. Identical page/control/result facts accumulate confirmation counts, at most once per source episode. Conflicting result types for the same control and page suppress display.

At each step the agent looks up prior facts for the current page. Traps rank first, followed by requirements and controls. Confirmation count and task-word overlap break ties. The top two can appear, each on at most its first two matching steps per episode. On a miss the actor receives the byte-identical NM prompt. Selection at read time is deterministic. The memory model is called at write time, with one extraction request per normal episode and possible retries.

## Why routes disappeared

In the 42-pair fixed-bank development replay, trap-exposed runs solved 7/8 against 4/8 empty. Runs displaying a route solved 5/12 against 8/12 empty. Correct directions could lead an agent to select a different target. After the harm gate failed, revision 4 removed route facts and revision 4a narrowed the overlap veto. The developers did not repeat the gate on the revised method. The later Q2 component comparisons use 12 eligible targets.

## Using the module

`rbv2.py` contains the method as run (revision 4a). After the runs, only the request wrapper `extract()` was adapted so that it also works without our episode harness. The prompt, reply parsing, evidence check, masking, bank and display logic are unchanged. Its pieces can be used on their own:

| Function | Role |
|---|---|
| `transition_log(steps, site_url)` | Builds the step log (page, action, observed result) from a BrowserGym trajectory |
| `extraction_prompt(log)` / `parse_items(reply)` | Builds the single fact-extraction request and parses the model's JSON reply |
| `admit(items, log, slots)` | Checks every proposed fact against the cited log steps and masks names and values |
| `snapshot(sources)` | Merges admitted facts from earlier tasks into a page-indexed bank |
| `display(snapshot, url, query, previous_matches)` / `step_prompt(...)` | Selects at most two facts for the current page and adds them to the actor's prompt |

`extract(log)` uses the published DeepSeek transport and requests logging through `RB_REDDIT106_EVIDENCE`. It uses the run harness's request journal when installed and the repository's bounded retry helper otherwise. To call another model, use `extraction_prompt` with your own client and pass the reply to `parse_items`.
