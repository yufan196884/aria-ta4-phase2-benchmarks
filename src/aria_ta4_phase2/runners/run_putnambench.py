"""DeepSeek Harness integration pilot over an explicit JSONL task manifest.

NOT an official PutnamBench loader/grader or GPU-throughput benchmark.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

from aria_ta4_phase2.agents.deepseek_harness_agent import DeepSeekHarnessAgent


def load_tasks(path: Path, limit: int) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for lineno, row in enumerate(stream, 1):
            if not row.strip():
                continue
            entry = json.loads(row)
            task_id, prompt = entry.get("task_id"), entry.get("prompt")
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError(f"line {lineno}: missing nonempty task_id")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"line {lineno}: missing nonempty prompt")
            if task_id in ids:
                raise ValueError(f"line {lineno}: duplicate task_id")
            ids.add(task_id)
            tasks.append({"task_id": task_id, "prompt": prompt})
            if len(tasks) >= limit:
                break
    if not tasks:
        raise ValueError("No tasks found")
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, type=Path, help="JSONL with task_id and prompt")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--patch", type=Path, default=Path("configs/deepseek_harness/eidf.patch.yml"))
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--model", default=os.getenv("LLM_MODEL_ID", "glm-local"))
    parser.add_argument("--max-output-tokens-per-request", type=int, default=8192)
    args = parser.parse_args()
    if args.limit < 1 or args.max_output_tokens_per_request < 1:
        parser.error("limit and max output tokens must be positive")
    if not args.patch.is_file() or not args.tasks.is_file():
        parser.error("Task manifest and patch must exist")
    tasks = load_tasks(args.tasks, args.limit)
    args.workspace.mkdir(parents=True, exist_ok=True)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "metadata.json").write_text(json.dumps({
        "run_type": "harness_integration_pilot_not_official_putnambench",
        "model": args.model, "tasks": len(tasks),
        "task_manifest_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
        "harness_patch_sha256": hashlib.sha256(args.patch.read_bytes()).hexdigest(),
        "proof_success_evaluated": False,
        "llm_base_url": os.getenv("LLM_BASE_URL"),
        "lean_server_url": os.getenv("LEAN_SERVER_URL"),
    }, indent=2) + "\n", encoding="utf-8")
    start = time.perf_counter()
    with DeepSeekHarnessAgent(
        provider="eidf-glm", model=args.model,
        workspace=args.workspace, dsh_home=args.run_dir / "dsh-home",
        patch=args.patch, max_tokens=args.max_output_tokens_per_request,
    ) as agent, (args.run_dir / "tasks.jsonl").open("w", encoding="utf-8") as out:
        for index, task in enumerate(tasks, 1):
            tic = time.perf_counter()
            sid = hashlib.sha256(task["task_id"].encode()).hexdigest()[:20]
            try:
                result = agent.solve(sid, task["prompt"])
                record = asdict(result)
                record["task_id"] = task["task_id"]
                record["runner_status"] = "completed"
            except Exception as exc:
                record = {"task_id": task["task_id"], "runner_status": "failed",
                          "error_type": type(exc).__name__, "error": str(exc)[:2000]}
            record["wall_time_s"] = time.perf_counter() - tic
            record["proof_verified"] = None
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{index}/{len(tasks)}] {task['task_id']}: {record['runner_status']}", flush=True)
    elapsed = time.perf_counter() - start
    (args.run_dir / "metrics.json").write_text(json.dumps({
        "tasks_attempted": len(tasks),
        "wall_time_s": elapsed,
        "task_throughput_per_second": len(tasks) / elapsed if elapsed else None,
        "proof_success_rate": None, "output_tokens_per_second": None,
        "note": "Agent orchestration pilot only; GPU metrics and trusted Lean scoring are not implemented.",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
