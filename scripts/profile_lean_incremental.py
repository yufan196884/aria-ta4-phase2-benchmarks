"""Profile repeated Lean elaboration over candidate revision histories (issue #44).

Run inside the verifier image (it needs the pinned REPL, the Mathlib project and
/proc), from a checkout mounted at /work:

    docker run --rm -v "$PWD:/work" -w /work -e PYTHONPATH=/work/src \
        --entrypoint python3 aria-kimina-lean:4.33.1-verifier-v1 \
        scripts/profile_lean_incremental.py --history-root scripts/lean_profile_histories \
        --out results/profiles/lean-incremental.jsonl

A history is an ordered list of complete candidate files: a directory of
``*.lean`` files (sorted by name), or every attempt in a Run's
``verifier-artifacts`` (``--run-dir``), in call order. For each history and
repeat, the script measures in separate REPL processes:

* ``stateless``: the Kimina-equivalent check (warm ``import Mathlib`` env 0,
  then the whole body with ``env: 0``), once per revision;
* ``prefix``: the same check on just the commands left unchanged from the
  previous revision (real Lean command boundaries from ``scripts/lean/CommandSpans.lean``);
  stateless minus prefix is the changed-suffix cost;
* ``incremental``: one Task-scoped REPL with ``incrementality: true``, compared
  message-by-message with ``stateless``.

Wall and CPU time, resident and peak memory, and restarts are recorded per call.
One JSON row per call goes to ``--out``; a summary goes to stdout and ``--summary``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Optional

from aria_ta4_phase2.serving.lean_repl import IncrementalLeanSession, repl_factory_from_env, split_header

SPANS_SCRIPT = Path(__file__).resolve().parent / "lean" / "CommandSpans.lean"


def load_histories(args) -> list[tuple[str, list[Path]]]:
    histories = []
    dirs = list(args.history)
    for root in args.history_root:
        dirs += sorted(p for p in Path(root).iterdir() if p.is_dir())
    for directory in dirs:
        histories.append((Path(directory).name, sorted(Path(directory).glob("*.lean"))))
    for run in args.run_dir:
        calls: dict[str, list[tuple[int, Path]]] = {}
        log = Path(run) / "verifier-calls.jsonl"
        for line in log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("source_path"):
                calls.setdefault(row["attempt_id"], []).append((row["call_index"], Path(run) / row["source_path"]))
        for attempt, rows in sorted(calls.items()):
            histories.append((f"{Path(run).name}/{attempt}", [p for _, p in sorted(rows)]))
    histories = [(name, files[:args.max_revisions]) for name, files in histories if len(files) >= 2]
    return histories[:args.max_histories] if args.max_histories else histories


def command_spans(files: list[Path], project: str) -> list[Optional[list[list[int]]]]:
    """Real Lean command byte spans per file, or None per file if Lean could not produce them."""
    paths = [str(f.resolve()) for f in files]
    proc = subprocess.run(["lake", "env", "lean", "--run", str(SPANS_SCRIPT), *paths],
                          cwd=project, capture_output=True, text=True)
    if proc.returncode:
        print(f"CommandSpans failed ({proc.returncode}): {proc.stderr[-2000:]}", file=sys.stderr)
    rows = {}
    for line in proc.stdout.splitlines():
        try:
            row = json.loads(line)
            rows[row["file"]] = [s for s in row["spans"] if s[1] > s[0]]
        except (ValueError, KeyError):
            continue
    return [rows.get(p) for p in paths]


def unchanged_prefix(old: bytes, new: bytes, old_spans, new_spans) -> dict[str, Any]:
    """Commands that end strictly before the first differing byte and exist in both files."""
    first_diff = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
    if old_spans is None or new_spans is None:
        return {"first_diff_byte": first_diff, "unchanged_commands": None, "total_commands": None,
                "prefix_end_byte": None}
    kept = [s for s in new_spans if s[1] < first_diff and s in old_spans]
    return {"first_diff_byte": first_diff, "unchanged_commands": len(kept), "total_commands": len(new_spans),
            "prefix_end_byte": max((s[1] for s in kept), default=None)}


def normalize(entry: dict[str, Any]) -> Any:
    """What the agent sees: messages and sorries with positions, independent of timing/env ids."""
    if entry.get("error"):
        return {"error": entry["error"].split(" in ")[0]}
    response = entry.get("response") or {}
    messages = sorted((m.get("severity"), json.dumps(m.get("pos")), json.dumps(m.get("endPos")), m.get("data"))
                      for m in response.get("messages") or [])
    sorries = sorted((json.dumps(s.get("pos")), s.get("goal")) for s in response.get("sorries") or [])
    return {"messages": messages, "sorries": sorries, "message": response.get("message")}


def summarize_entry(entry: dict[str, Any]) -> dict[str, Any]:
    response = entry.get("response") or {}
    messages = response.get("messages") or []
    stats = entry.get("verifier_stats") or {}
    return {"wall_s": entry.get("time"), "cpu_s": stats.get("cpu_s"), "header_time_s": stats.get("header_time_s"),
            "rss_bytes": stats.get("rss_bytes"), "peak_rss_bytes": stats.get("peak_rss_bytes"),
            "restart_reason": stats.get("restart_reason"), "error": entry.get("error"),
            "errors": sum(m.get("severity") == "error" for m in messages),
            "first_error": next((m.get("data", "")[:160] for m in messages if m.get("severity") == "error"), None),
            "sorries": len(response.get("sorries") or [])}


def profile_history(name, files, factory, args, emit) -> dict[str, Any]:
    sources = [f.read_bytes() for f in files]
    spans = command_spans(files, args.project) if not args.no_spans else [None] * len(files)
    prefixes = [None] + [unchanged_prefix(sources[k - 1], sources[k], spans[k - 1], spans[k])
                         for k in range(1, len(files))]
    base = {"history": name}
    per_repeat = []
    for repeat in range(args.repeats):
        modes = ["stateless", "incremental"] if repeat % 2 == 0 else ["incremental", "stateless"]
        results: dict[str, list[dict]] = {}
        for mode in modes:
            session = IncrementalLeanSession(factory, incremental=(mode == "incremental"))
            entries = []
            for k, source in enumerate(sources):
                code = source.decode("utf-8")
                entry = session.check(code, args.timeout, custom_id=f"{name}:{k}")
                entries.append(entry)
                row = {**base, "mode": mode, "repeat": repeat, "revision": k, "file": str(files[k]),
                       "sha256": hashlib.sha256(source).hexdigest(), **summarize_entry(entry)}
                if k and prefixes[k]:
                    row.update(prefixes[k])
                emit(row)
                if mode == "stateless" and k and prefixes[k] and prefixes[k]["prefix_end_byte"] is not None \
                        and split_header(source[:prefixes[k]["prefix_end_byte"]].decode()).header == split_header(code).header:
                    prefix_code = source[:prefixes[k]["prefix_end_byte"]].decode("utf-8")
                    pre = session.check(prefix_code, args.timeout, custom_id=f"{name}:{k}:prefix")
                    emit({**base, "mode": "prefix", "repeat": repeat, "revision": k, **prefixes[k],
                          **summarize_entry(pre)})
                    entry["prefix_wall_s"] = pre.get("time") if not pre.get("error") else None
            session.close()
            results[mode] = entries
        agree = [normalize(a) == normalize(b) for a, b in zip(results["stateless"], results["incremental"])]
        emit({**base, "mode": "agreement", "repeat": repeat, "agree": agree,
              "disagreeing_revisions": [k for k, ok in enumerate(agree) if not ok]})
        per_repeat.append((results, agree))
    return summarize_history(name, per_repeat, prefixes)


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def summarize_history(name, per_repeat, prefixes) -> dict[str, Any]:
    n = len(prefixes)
    def col(mode, key, k):
        return _median([(r[mode][k].get(key) if key in ("time", "prefix_wall_s")
                         else (r[mode][k].get("verifier_stats") or {}).get(key)) for r, _ in per_repeat])
    later = range(1, n)  # revision 0 includes the cold header in both modes
    full = [col("stateless", "time", k) for k in later]
    inc = [col("incremental", "time", k) for k in later]
    prefix = [col("stateless", "prefix_wall_s", k) for k in later]
    total = lambda xs: sum(x for x in xs if x is not None)
    rss = lambda mode: _median([max((e.get("verifier_stats") or {}).get("rss_bytes") or 0 for e in r[mode])
                                for r, _ in per_repeat])
    return {
        "history": name, "revisions": n,
        "cold_header_s": col("stateless", "header_time_s", 0),
        "stateless_s": total(full), "incremental_s": total(inc),
        "saving_s": total(full) - total(inc),
        "saving_fraction": (1 - total(inc) / total(full)) if total(full) else None,
        "unchanged_prefix_s": total(prefix), "changed_suffix_s": total(full) - total(prefix),
        "prefix_fraction": total(prefix) / total(full) if total(full) else None,
        "per_revision": [{"revision": k, "stateless_s": col("stateless", "time", k),
                          "incremental_s": col("incremental", "time", k),
                          "prefix_s": col("stateless", "prefix_wall_s", k) if k else None,
                          "stateless_cpu_s": col("stateless", "cpu_s", k),
                          "incremental_cpu_s": col("incremental", "cpu_s", k),
                          "unchanged_commands": (prefixes[k] or {}).get("unchanged_commands"),
                          "total_commands": (prefixes[k] or {}).get("total_commands")} for k in range(n)],
        "max_rss_stateless_bytes": rss("stateless"), "max_rss_incremental_bytes": rss("incremental"),
        "all_agree": all(all(a) for _, a in per_repeat),
    }


def memory_growth(name, files, factory, args, emit) -> dict[str, Any]:
    """Replay the history cyclically for --memory-checks checks per mode; resident memory after each."""
    sources = [f.read_text(encoding="utf-8") for f in files]
    growth = {}
    for mode in ("stateless", "incremental"):
        session = IncrementalLeanSession(factory, incremental=(mode == "incremental"))
        rss, times = [], []
        for i in range(args.memory_checks):
            entry = session.check(sources[i % len(sources)], args.timeout, custom_id=f"{name}:mem:{i}")
            stats = entry.get("verifier_stats") or {}
            rss.append(stats.get("rss_bytes"))
            times.append(entry.get("time"))
            emit({"history": name, "mode": f"memory-{mode}", "check": i, "wall_s": entry.get("time"),
                  "rss_bytes": stats.get("rss_bytes"), "restart_reason": stats.get("restart_reason")})
        session.close()
        first = next((r for r in rss if r), None)
        growth[mode] = {"checks": len(rss), "rss_first_bytes": first, "rss_last_bytes": rss[-1],
                        "growth_per_check_bytes": (rss[-1] - first) / (len(rss) - 1) if first and rss[-1] and len(rss) > 1 else None,
                        "median_wall_s": _median(times)}
    return {"history": name, **growth}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history", action="append", default=[], type=Path, help="Directory of ordered .lean files")
    parser.add_argument("--history-root", action="append", default=[], type=Path,
                        help="Directory whose subdirectories are histories")
    parser.add_argument("--run-dir", action="append", default=[], type=Path,
                        help="Run directory; each attempt's verifier-artifacts form one history")
    parser.add_argument("--max-histories", type=int, default=0)
    parser.add_argument("--max-revisions", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=2, help="Mode order alternates between repeats")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-check budget, header included")
    parser.add_argument("--project", default=os.environ.get("LEAN_SERVER_PROJECT_DIR", "/mathlib4"))
    parser.add_argument("--no-spans", action="store_true", help="Skip command boundaries (no prefix cost)")
    parser.add_argument("--memory-checks", type=int, default=0,
                        help="Instead of profiling, replay each history cyclically this many times per mode "
                             "and record resident memory after every check (checkpoint overhead)")
    parser.add_argument("--out", type=Path, required=True, help="JSONL of every measured call")
    parser.add_argument("--summary", type=Path, help="Summary JSON (default: <out>.summary.json)")
    args = parser.parse_args()
    histories = load_histories(args)
    if not histories:
        raise SystemExit("No history with at least two revisions")
    factory = repl_factory_from_env()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
            "cpu_count": os.cpu_count(), "python": sys.version.split()[0], "timeout_s": args.timeout,
            "repeats": args.repeats, "repl": os.environ.get("LEAN_SERVER_REPL_PATH"),
            "lean_version": os.environ.get("LEAN_SERVER_LEAN_VERSION"),
            "cgroup_cpu_max": _read("/sys/fs/cgroup/cpu.max"), "cgroup_memory_max": _read("/sys/fs/cgroup/memory.max")}
    with args.out.open("w", encoding="utf-8") as out:
        def emit(row):
            out.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}) + "\n")
            out.flush()
        emit({"mode": "meta", **meta})
        summaries = []
        for name, files in histories:
            print(f"profiling {name} ({len(files)} revisions)", file=sys.stderr, flush=True)
            run = memory_growth if args.memory_checks else profile_history
            summaries.append(run(name, files, factory, args, emit))
    summary = {"meta": meta, ("memory" if args.memory_checks else "histories"): summaries}
    (args.summary or args.out.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def _read(path: str) -> Optional[str]:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


if __name__ == "__main__":
    main()
