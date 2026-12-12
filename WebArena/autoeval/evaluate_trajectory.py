# coding=utf-8
# Copyright 2026 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import gzip
import pickle
import json
import argparse
import traceback
import ast
from utils.run_integrity import validate_summary, parse_self_judgment
from autoeval.evaluator import Evaluator
from autoeval.clients import CLIENT_DICT


def _extract_think_from_output(ai: dict) -> str:
    """Extract think text from agent info, falling back to chat_messages."""
    think = ai.get("think", "")
    if think:
        return think
    # Model may put reasoning outside <think> tags — extract text before <action>
    msgs = ai.get("chat_messages", [])
    if len(msgs) >= 3:
        output = str(msgs[-1])
        action_idx = output.find("<action>")
        if action_idx > 0:
            raw = output[:action_idx].strip()
            raw = re.sub(r"</?think>", "", raw).strip()
            if raw:
                return raw
    return think


def extract_think_and_action(folder: str) -> tuple[list[str], list[str], list[str]]:
    """Extract think/action/obs triples from step pkl files."""
    step_files = sorted(
        [f for f in os.listdir(folder) if re.match(r"step_\d+\.pkl\.gz", f)],
        key=lambda f: int(re.findall(r"\d+", f)[0])
    )
    think_list = []
    action_list = []
    obs_list = []
    for f in step_files:
        try:
            with gzip.open(os.path.join(folder, f), 'rb') as fh:
                data = pickle.load(fh)
            ai = data.agent_info or {}
            think = _extract_think_from_output(ai)
            # Terminal steps have no next action but contain the resulting
            # page state. The self-judge must see that state too.
            obs = data.obs
            axtree = obs.get("axtree_txt", "") if isinstance(obs, dict) else ""
            obs_list.append(axtree or think)
            action = ai.get("action", "")
            if not action:  # skip empty action steps
                continue
            think_list.append(think)
            action_list.append(action)
        except Exception as error:
            raise RuntimeError(f"Cannot read trajectory step {f}") from error
    return think_list, action_list, obs_list

def extract_response(action):
    # String slicing at the first ')' corrupts answers containing parentheses
    # and batches such as click(...); send_msg_to_user(...).
    for node in reversed(ast.parse(action).body):
        call = node.value if isinstance(node, ast.Expr) else None
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "send_msg_to_user":
            value = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "text"), None)
            response = ast.literal_eval(value)
            if not isinstance(response, str):
                raise ValueError("Final response must be a string")
            return response
    return ""


def extract_task_response(folder, action):
    """Keep normal parsing; on syntax errors use only a proven delivered message.

    BrowserGym can execute high-level calls embedded in prose. Never infer a
    response from that prose: require the saved terminal observation to prove
    that this exact action succeeded and appended exactly one assistant message.
    """
    try:
        return extract_response(action)
    except SyntaxError:
        pass
    from pathlib import Path
    import hashlib
    from utils.evaluation_log import write_event
    directory = Path(folder)
    files = sorted(directory.glob("step_*.pkl.gz"),
                   key=lambda p: int(p.name.split("_")[1].split(".")[0]))
    if len(files) < 2:
        raise RuntimeError("Cannot recover response without saved before/after states")
    states = []
    for path in files[-2:]:
        with gzip.open(path, "rb") as stream:
            states.append(pickle.load(stream))
    before, final = states
    if not (final.terminated or final.truncated):
        raise RuntimeError("Response recovery requires a terminal trajectory")
    if not isinstance(before.obs, dict) or not isinstance(final.obs, dict):
        raise RuntimeError("Response recovery requires saved observations")
    if final.obs.get("last_action") != action or final.obs.get("last_action_error") != "":
        raise RuntimeError("Cannot recover response from an unconfirmed or failed action")
    previous = list(before.obs.get("chat_messages", ()))
    messages = list(final.obs.get("chat_messages", ()))
    if not previous or messages[:len(previous)] != previous or len(messages) != len(previous) + 1:
        raise RuntimeError("Ambiguous saved response history")
    message = messages[-1]
    if message.get("role") != "assistant" or not isinstance(message.get("message"), str):
        raise RuntimeError("No unique delivered assistant response")
    response = message["message"]
    write_event("response_extraction_recovered", source="saved_terminal_chat", raw_action=action,
                delivered_response=response,
                observation_files=[{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                   for path in files[-2:]],
                new_actor_calls=0, benchmark_score_changed=False)
    return response


def process_sample(
    idx, traj_info, log_save_path,
    model, eval_version,
):
    clients = {model: CLIENT_DICT[model](model_name=model)}
    evaluator = Evaluator(clients, log_save_path=log_save_path + "/trajs")
    try:
        out, _ = evaluator(traj_info, model, eval_version)
        eval_result = parse_self_judgment(out["status"])
        return [{
                "idx": idx,
                "gt": traj_info["eval"],
                "rm": eval_result,
                "thoughts": out["thoughts"],
                "uid": traj_info["traj_name"],
        }]
    except Exception as e:
        # Never turn a failed API/parser call into a negative training signal.
        raise RuntimeError(f"Self-judge failed for task {idx}: {type(e).__name__}") from None


def main():
    validate_summary(args.result_dir)
    # load task config
    task_id = args.result_dir.split('/')[-1].split(".")[1]
    config_path = os.path.join("config_files", f"{task_id}.json")
    config = json.load(open(config_path))

    # load trajectory from pkl step files
    think_list, action_list, obs_list = extract_think_and_action(args.result_dir)
    actions = [act for act in action_list]
    if action_list and "send_msg_to_user" in action_list[-1]:
        response = extract_task_response(args.result_dir, action_list[-1])
    else:
        response = ""

    # load summary info
    summary_path = os.path.join(args.result_dir, "summary_info.json")
    summary = json.load(open(summary_path, 'r'))

    # collect traj info
    image_paths = [
        os.path.join(args.result_dir, f) for f in os.listdir(args.result_dir)
        if f.startswith("screenshot_step_") and (f.endswith(".jpg") or f.endswith(".png"))
    ]
    image_paths = sorted(image_paths, key=lambda x: int(x.split('/')[-1].split("_")[-1].split(".")[0]))
    # Use actual page content (axtree_txt) as captions for autoeval.
    # The agent's think text is often empty, leaving the evaluator blind.
    # The axtree gives the evaluator real webpage content to verify answers against.
    # Figure 10 requires the final state; do not silently cut off its evidence.
    captions_for_eval = obs_list

    traj_info = {
        "intent": config["intent"],
        "response": response,
        "captions": captions_for_eval,
        "thinks": think_list,
        "actions": actions,
        "traj_name": config["task_id"],
        "image_paths": image_paths,
        "images": image_paths,
        "eval": summary["cum_reward"]
    }

    # evaluate trajectory
    log_save_path = os.path.join(args.log_dir, args.result_dir.split('/')[-1])
    print("Log Save Path:", log_save_path)
    os.makedirs(log_save_path + "/trajs", exist_ok=True)
    eval_info = process_sample(
        idx=config["task_id"], traj_info=traj_info,
        log_save_path=log_save_path,
        model=args.model, eval_version=args.prompt,
    )
    output_eval_path = os.path.join(args.result_dir, f"{args.model}_autoeval.json")
    json.dump(eval_info, open(output_eval_path, 'w'))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", type=str, required=True,
                        help="Path to the result directory, e.g., 'webarena.0'.")
    # autoeval
    parser.add_argument("--model", type=str, default="gemini-2.5-flash",
                        choices=['deepseek-flash', 'gemini-2.5-flash', 'claude-3-7-sonnet@20250219', 'gemini-2.5-pro', "google/gemma-3-12b-it"])
    parser.add_argument("--prompt", type=str, default="text",
                        choices=["text", "vision"])
    parser.add_argument("--log_dir", type=str, default=None,
                        help="Path to the output directory.")

    args = parser.parse_args()

    if args.model == "gpt-4o" and args.prompt != "vision":
        print(f"Waring: use vision prompt by default for {args.model}.")
        args.prompt = "vision"

    main()
