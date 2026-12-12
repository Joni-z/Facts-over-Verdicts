# RB-V2 frozen texts, Revision 4 (2026-12-08): Revision 1 texts, the Revision 2 gloss rule, no route type. Replaces PROMPTS.md. Use verbatim; fill only the braces.

## W2 selection prompt (one call per episode)
You are given a user task and a machine-recorded log of what happened on a website while an agent worked on it. Each step shows the
page, the action and the observed result. Select at most 3 facts about how this website's interface behaves that a newcomer would not
guess and that would save steps or avoid a mistake in a later task on the same website.
Types:
- trap: a step after which the agent could not make progress (nothing changed, an error, a page with no way forward, or leaving the
  website).
- requirement: a step where the site rejected or ignored an action and showed what it needs.
- control: one step where a control did something other than what its name suggests.
Rules: cite only steps from the log. The gloss must describe only what the cited steps show. Do not claim what would happen after the log ends. Do not say whether the task was completed. Do not say which item, forum, user, text or answer to
choose. Skip steps any user would do without thinking. If nothing qualifies, return an empty list. The agent can only act on elements
of the page (click, type into fields, select options, hover, press keys on an element, scroll) and send messages; it cannot use the
browser address bar or type a URL to navigate.
For each fact, list under "entities" every string in the cited steps that names a specific item (a forum, post, user, product, order,
file or search text) rather than a part of the interface, with a one- or two-word kind, so that it can be replaced by a placeholder.
{flag_line}
Answer with JSON only: a list of objects {"type": "trap" | "requirement" | "control", "steps": [...], "entities": [{"text": "...", "kind": "..."}], "gloss": "<when
this matters, at most 25 words>"}. Add "alternative": "<at most 20 words>" only to a trap, and only if a note above says the agent
ran out of actions or left the website; it must name, in single quotes, an element that is visible on the page of the cited step.

Task: {query}
Log:
{transition_log}

flag_line is exactly one of: "Note: the agent used all 30 allowed actions without finishing." / "Note: the episode ended on a page
outside the website." / (empty line).

## W4 rendering template (deterministic; the fact body comes from the log, with listed entities replaced by {kind})
single step: On "{title}" ({path}): {action} -> {result}.
route: From "{title0}" ({path0}): {action1} -> {result1}; {action2} -> {result2} ...
result is one of: opens "{title}" ({path})[; shows: {signal}] | the page updates; shows: {signal} | nothing changes |
error: {message} | leaves the website ({host})
then, if kept: Note: {gloss}  and, if present: Untested alternative: {alternative}
Paths are path plus query keys, cut to 80 characters. Titles and signals are cut to 120 characters.

## Block shown in the actor's memory slot on a step whose page has matching facts (at most 2 facts)
Site notes for this page: facts recorded automatically in earlier sessions about how this page's controls behave. They do not say
which item, page or answer your task needs.
- {fact}
- {fact}
