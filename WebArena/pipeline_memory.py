# Copyright 2026 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import json
import argparse
from subprocess import Popen
import random
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import sys
from utils.run_integrity import require_empty_directory, atomic_json
from utils.paper_protocol import validate_paper_run

def main():
    # collect examples
    config_files = [
        os.path.join("config_files", f) for f in os.listdir("config_files")
        if f.endswith(".json") and f.split(".")[0].isdigit()
    ]
    config_files = sorted(config_files, key=lambda x: int(x.split("/")[-1].split(".")[0]))
    config_list = [json.loads(Path(f).read_text()) for f in config_files]
    if args.website == "multi":
        config_flags = []
        for config in config_list:
            if len(config["sites"]) != 1 and "map" not in config['sites']:
                config_flags.append(True)
            else:
                config_flags.append(False)
    else:
        config_flags = [config["sites"] == [args.website] for config in config_list]
    task_ids = [config["task_id"] for config, flag in zip(config_list, config_flags) if flag]
    # random.shuffle(task_ids)

    if args.end_index == None: 
        args.end_index = len(task_ids)

    if args.prev_id != -1:
        raise ValueError("Unsafe resume is disabled; use a fresh run with an explicit task slice")
    if args.judge != "autoeval":
        raise ValueError("The label-free baseline requires --judge autoeval; GT-assisted runs are a different protocol")
    if not 0 <= args.start_index < args.end_index <= len(task_ids):
        raise ValueError("Invalid or empty task slice")
    output_dir = require_empty_directory(args.output_dir)
    memory_dir = Path(args.memory_dir).resolve() if args.memory_dir else output_dir / "memories"
    if args.memory_mode != "no_memory":
        require_empty_directory(memory_dir)
        if output_dir == memory_dir or memory_dir in output_dir.parents:
            raise ValueError("Memory directory must not equal or contain the result directory")
    planned = args.task_ids if args.task_ids is not None else task_ids[args.start_index:args.end_index]
    if not planned or len(planned) != len(set(planned)) or not set(planned) <= set(task_ids):
        raise ValueError("Explicit task IDs must be unique and belong to the selected site")
    protocol = validate_paper_run(args.model, args.memory_mode, planned, Path("config_files"))
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.memory_mode != "no_memory":
        memory_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)
    os.environ["RB_RUN_ID"] = output_dir.name
    os.environ["RB_API_USAGE_LOG"] = str(output_dir / "api-usage.jsonl")
    os.environ["RB_GT_EVAL_LOG"] = str(output_dir / "benchmark-eval-events.jsonl")
    os.environ["RB_EVAL_LOG_DIR"] = str(output_dir / "evaluation-audit")
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(), "state": "running",
        "model": args.model, "memory_mode": args.memory_mode, "judge": args.judge,
        "planned_task_ids": planned, "completed_task_ids": [],
        "memory_dir": str(memory_dir), "evaluation": "benchmark cum_reward, not memory self-judge",
        "evaluation_log": {"schema_version": 1, "directory": os.environ["RB_EVAL_LOG_DIR"],
                           "html": "exact existing evaluator input, before and after HTML unescape",
                           "llm": "exact self-judge/benchmark-judge requests, raw completions and parsed labels"},
        "protocol": protocol,
        "task_config_sha256": {str(tid): hashlib.sha256(Path(f"config_files/{tid}.json").read_bytes()).hexdigest() for tid in planned},
        "backends": {name: os.environ.get(name) for name in (
            "RB_DEEPSEEK_REASONING_EFFORT", "RB_EMBEDDING_PROVIDER",
            "RB_EMBEDDING_MODEL", "RB_EMBEDDING_API", "RB_BENCHMARK_JUDGE_MODEL")},
        "source_sha256": {str(path.relative_to(Path(__file__).resolve().parents[1])):
                          hashlib.sha256(path.read_bytes()).hexdigest()
                          for base in (Path(__file__).resolve().parent,
                                       Path(__file__).resolve().parents[1] / "third_party/webarena")
                          for path in base.rglob("*.py")},
    }
    manifest_path = output_dir / "run-manifest.json"
    atomic_json(manifest_path, manifest)

    def run_stage(command, tid, stage):
        os.environ["RB_TASK_ID"] = str(tid)
        manifest.update(current_task_id=tid, current_stage=stage)
        atomic_json(manifest_path, manifest)
        try:
            process = Popen(command)
            code = process.wait()
            if code != 0:
                raise RuntimeError(f"{stage} failed for task {tid}, exit={code}; run is incomplete")
        except BaseException as error:
            manifest.update(state="incomplete", error_type=type(error).__name__)
            atomic_json(manifest_path, manifest)
            raise

    for tid in planned:

        # step 1: run inference
        run_cmd = [
            sys.executable, "run.py",
            "--task_name", f"webarena.{tid}",
            "--model_name", args.model,
            "--results_path", f"{args.output_dir}",
        ]
        if args.memory_mode != "no_memory":
            run_cmd += ["--memory_path", f"{memory_dir}/{args.website}.txt"]
        run_stage(run_cmd, tid, "actor")

        # step 2: run evaluation
        run_stage([
            sys.executable, "-m", "autoeval.evaluate_trajectory",
            "--result_dir", f"{args.output_dir}/webarena.{tid}",
            "--model", args.model,
            "--log_dir", str(output_dir / "self-judge-logs"),
        ], tid, "self_judge")

        if args.memory_mode == "no_memory":
            manifest["completed_task_ids"].append(tid)
            atomic_json(manifest_path, manifest)
            continue

        # step 3: extract new memory items
        run_stage([
            sys.executable, "induce_memory.py",
            "--result_dir", args.output_dir,
            "--task", f"webarena.{tid}",
            "--criteria", args.judge,
            "--memory_mode", args.memory_mode,
            "--model", args.model,
            "--output_path", f"{memory_dir}/{args.website}.jsonl"
        ], tid, "memory_extraction")
        manifest["completed_task_ids"].append(tid)
        atomic_json(manifest_path, manifest)

    manifest.update(state="completed", finished_at=datetime.now(timezone.utc).isoformat())
    atomic_json(manifest_path, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--website", type=str, required=True,
                        choices=["shopping", "shopping_admin", "gitlab", "reddit", "multi"])
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=None)
    parser.add_argument("--task_ids", type=int, nargs="+", default=None,
                        help="Explicit ordered task IDs, e.g. a predeclared diagnostic pilot")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model", type=str, default=os.environ.get("RB_MODEL", "gemini-2.5-flash"),
                        choices=["deepseek-flash", "gemini-2.5-flash", "claude-3-7-sonnet@20250219", "gemini-2.5-pro", "google/gemma-3-12b-it"])
    parser.add_argument("--prev_id", type=int, default=-1)
    parser.add_argument("--memory_mode", type=str, default="reasoningbank",
                        choices=["no_memory", "reasoningbank", "awm", "synapse"])
    parser.add_argument("--judge", type=str, default="autoeval")
    parser.add_argument("--memory_dir", type=str, default=None,
                        help="Separate memory directory for this run.")
    args = parser.parse_args()

    main()
