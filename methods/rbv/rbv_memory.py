"""RB-V memory operations. The caller supplies only agent-visible data."""
from pathlib import Path
import gzip
import json
import pickle

MODEL = "deepseek-flash"
JUDGE_RULE = (
    "Additional rule: the agent's own statement that it has finished is not evidence. "
    "If the task asks to change something on the website (for example create, edit, delete, "
    "post, vote or subscribe), answer success only if the final page shows that the requested "
    "change exists. Otherwise judge as before."
)
SELECTOR = (
    "A web agent is about to start a new task. Below are up to 5 notes saved from earlier "
    "tasks on the same website, each with the earlier task's query. Pick the one note whose "
    "earlier task asks for the same kind of operation with the same success criterion as the "
    "new task, so that its procedure can be followed directly with only names or values "
    "changed. If no note qualifies, answer NONE. Answer with only the note number or NONE."
)
FAILURE = (
    "You are given a user query and the trajectory of a web agent that failed it. The failure "
    "is certain: {reason}. Find the concrete interface step that made the attempt fail (for "
    "example an element that led somewhere unexpected, an action repeated without progress, "
    "or a page that could not be left) and state what the agent should do instead in that "
    "situation. Describe only how to operate the website's interface. Do not recommend which "
    "forum, post, user, item or text to choose. "
    "The agent can only act on elements of the page (click, type into fields, select options, hover, "
    "press keys on an element, scroll) and send messages; it cannot use the browser address bar or "
    "type a URL to navigate, so recommend only steps that use these actions."
)
REASONS = {
    "step_limit": "the agent used all 30 allowed steps without finishing",
    "off_site": "the agent ended on a page outside the website",
}


def read_steps(folder):
    """Load a contiguous trajectory in order, retaining at most one native step in memory."""
    paths = sorted(Path(folder).glob("step_*.pkl.gz"), key=lambda p: int(p.name.split("_")[1].split(".")[0]))
    for i, path in enumerate(paths):
        with gzip.open(path) as stream:
            step = pickle.load(stream)
        if step.step != i:
            raise ValueError("Incomplete trajectory")
        yield step


def judge_input(intent, steps):
    from autoeval.evaluate_trajectory import _extract_think_from_output, extract_response

    thinks, actions, captions = [], [], []
    last = None
    for last in steps:
        info = last.agent_info or {}
        action = info.get("action", "")
        if action:
            think = _extract_think_from_output(info)
            tree = (last.obs or {}).get("axtree_txt", "")
            thinks.append(think)
            actions.append(action)
            captions.append(tree[:40000] if tree else think)
    if last is None:
        raise ValueError("No trajectory")
    final_page = (last.obs or {}).get("axtree_txt", "")
    if not (last.agent_info or {}).get("action") and not last.action and final_page:
        captions.append(final_page[:40000])
    response = extract_response(actions[-1]) if actions and "send_msg_to_user" in actions[-1] else ""
    return dict(intent=intent, thinks=thinks, actions=actions, response=response, captions=captions)


def judge_request(info, with_rule=False):
    """Capture the exact frozen evaluator messages (the B arm added the terminal caption)."""
    from autoeval.evaluator import Evaluator

    class Capture:
        def one_step_chat(self, text, system_msg):
            self.user = text
            self.system = system_msg
            return 'Thoughts: capture\nStatus: "success"', None

    capture = Capture()
    Evaluator({MODEL: capture}).eval_text(info, MODEL)
    system = capture.system + ("\n" + JUDGE_RULE if with_rule else "")
    return dict(system=system, user=capture.user)


def judge_once(request):
    from autoeval.clients import CLIENT_DICT
    from autoeval.prompts import extract_content
    from utils.reddit106_judge_retry import InvalidJudgeOutput

    reply, _ = CLIENT_DICT[MODEL](model_name=MODEL).one_step_chat(request["user"], system_msg=request["system"])
    status = extract_content(reply, "Status:").replace('"', "").lower()
    if status not in {"success", "failure"}:
        raise InvalidJudgeOutput("Invalid status")
    return dict(status=status, thoughts=extract_content(reply, "Thoughts:"))


def extraction_request(query, thinks, actions, kind, thoughts=""):
    from induce_memory import format_trajectory
    from prompts.memory_instruction import FAILED_SI, SUCCESSFUL_SI

    user = f"**Query:** {query}\n\n**Trajectory:**\n{format_trajectory(thinks, actions)}"
    if kind == "success":
        if thoughts:
            user += f"\n\nThe task succeeded because: {thoughts}"
        system = SUCCESSFUL_SI
    else:
        _, separator, output_format = FAILED_SI.partition("## Output Format")
        if not separator:
            raise ValueError("Frozen output format missing")
        system = FAILURE.format(reason=REASONS[kind]) + "\n\n" + separator + output_format
    return dict(system=system, user=user)


def extract_once(request):
    from utils.clients import CLIENT_DICT
    reply, _ = CLIENT_DICT[MODEL](model_name=MODEL).one_step_chat(
        request["user"], system_msg=request["system"], temperature=1.0
    )
    return reply


def actor_memory_path(injected_text, path):
    """Pass None into the frozen actor on abstention, including exhausted selection."""
    return str(path) if injected_text else None


def procedure_calls(action, observation):
    from browsergym.core.action.parsers import NamedArgument, highlevel_action_parser

    nodes = {
        str(node["browsergym_id"]): (node["role"]["value"], node.get("name", {}).get("value", ""))
        for node in observation.get("axtree_object", {}).get("nodes", [])
        if node.get("browsergym_id") is not None and node.get("role", {}).get("value")
    }
    calls = sum(highlevel_action_parser.search_string(action).as_list(), [])
    rendered = []
    for name, args in calls:
        bid_args = {
            "drag_and_drop": ("from_bid", "to_bid"), "click": ("bid",), "dblclick": ("bid",),
            "fill": ("bid",), "select_option": ("bid",), "press": ("bid",), "hover": ("bid",),
            "focus": ("bid",), "clear": ("bid",), "upload_file": ("bid",),
        }.get(name, ())
        parts = []
        for pos, arg in enumerate(args):
            keyword = arg.name if isinstance(arg, NamedArgument) else None
            value = arg.value if keyword else arg
            if keyword in bid_args or (keyword is None and pos < len(bid_args)):
                target = nodes.get(str(value))
                if target:
                    text = target[0] + " " + json.dumps(target[1], ensure_ascii=False)
                else:
                    text = "[element absent from this observation]"
            else:
                text = repr(value)
            parts.append((keyword + "=" if keyword else "") + text)
        rendered.append(f"{name}({', '.join(parts)})")
    return rendered


def episode_ending(final_url, actions, site_url, limit=30):
    """Use only the final visible URL and the actor's submitted actions."""
    from urllib.parse import urlsplit
    from browsergym.core.action.parsers import highlevel_action_parser
    host = urlsplit(final_url or "").hostname
    if host and host.lower() != urlsplit(site_url).hostname:
        return "off_site"
    for action in actions:
        calls = sum(highlevel_action_parser.search_string(action or "").as_list(), [])
        if any(name == "send_msg_to_user" for name, _ in calls):
            return "message"
    return "step_limit" if len(actions) == limit else "evaluator"



def write_kind(ending, verdict):
    if ending in REASONS:
        return ending
    return "success" if verdict and verdict.get("status") == "success" else None


def note_text(note):
    text = "\n\n".join(note["memory_items"])
    if note.get("procedure"):
        lines = [f"{i}. {item}" for i, item in enumerate(note["procedure"], 1)]
        text += "\n\nProcedure used in the earlier task:\n" + "\n".join(lines)
    return text


def selector_request(query, notes):
    if len(notes) > 5:
        raise ValueError("Expected at most five source tasks")
    body = [f"New query: {query}"]
    for i, note in enumerate(notes, 1):
        body.append(f"Note {i}\nEarlier query: {note['query']}\n{note_text(note)}")
    return dict(system=SELECTOR, user="\n\n".join(body))


def selector_once(request, count):
    from types import SimpleNamespace
    from utils.deepseek_transport import DeepSeekTransport
    from utils.reddit106_judge_retry import InvalidJudgeOutput
    config = SimpleNamespace(system_instruction=request["system"], temperature=0, max_output_tokens=None)
    try:
        reply = DeepSeekTransport("selector").generate_content(model=MODEL, contents=request["user"], config=config)
    except RuntimeError as exc:
        raise InvalidJudgeOutput("Incomplete selector response") from exc
    from utils.reddit106_evidence import record
    from utils.reddit106_evidence import sha256
    record("selector_reply", answer_text=reply.text, user_sha256=sha256(request["user"]))
    return parse_selector(reply.text, count)


def parse_selector(text, count):
    import re
    from utils.reddit106_judge_retry import InvalidJudgeOutput

    markers = re.findall(r"(?<!\w)(NONE|[0-9]+)(?!\w)", text.upper())
    if len(markers) == 1:
        answer = markers[0]
        if answer == "NONE" or answer in {str(i) for i in range(1, count + 1)}:
            if not re.search(r"\b(?:not|reject|exclude)\s+(?:note\s*)?[*#` ]*" + answer + r"\b",text,re.I):
                return answer
    raise InvalidJudgeOutput("Unclear or ineligible selector choice")



def rank(query, tid, bank, embeddings, limit=5):
    """Reuse the formal pinned raw and instruction-prefixed cosine computation."""
    from memory_management import screening
    ids = [str(n["task_id"]) for n in bank]
    if len(ids) != len(set(ids)) or any(int(s) >= int(tid) for s in ids):
        raise ValueError("Prior bank must contain only distinct earlier tasks")
    _, ranked = screening(cur_query=query, cache_path=str(embeddings), task_id=str(tid), prefer_model="gemini")
    if len(ranked) != len(ids) or set(ranked) != set(ids):
        raise ValueError("Embedding IDs differ from the immutable bank")
    by_id = dict(zip(ids, bank))
    return [by_id[s] for s in ranked[:limit]]


def select_note(query, ranked, choose):
    """A malformed response exhausts to abstention. Only explicit NONE opens fallback."""
    log = {}
    for stage in ("success", "failure"):
        pool = [row for row in ranked if row["kind"] == stage][:5]
        ids = [row["task_id"] for row in pool]
        log[stage] = dict(top5=ids, answer=None, state="empty")
        if not pool:
            continue
        answer = choose(stage, selector_request(query, pool), len(pool))
        log[stage].update(answer=answer, state="exhausted" if answer is None else "answered")
        if answer is None:
            return None, None, log
        if answer != "NONE":
            return pool[int(answer)-1], stage, log
    return None, None, log


def injected_note(note):
    if not note:
        return ""
    text = note_text(note)
    if note["kind"] == "success":
        text = "Earlier task query: " + note["query"] + "\n\n" + text
    return text.strip()
