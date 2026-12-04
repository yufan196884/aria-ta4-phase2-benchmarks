"""Write per-variant run configs and commands for the PutnamBench ablations (#46).

    python scripts/plan_ablations.py configs/ablations/putnambench_diagnostic.yaml \
        --stage diagnostic --out ablation-plan/ [--set mathlib_revision=<sha> ...] [--variants B,C]

For each variant this writes ``<out>/<variant>.yaml`` (the base config plus the
variant's overrides, the stage's N and any ``--set`` values) and ``<out>/plan.json``
with the resolved Problem IDs, factor levels, repo ref, verifier image, the
commands to run and grade it, and a SHA-256 of each config. It refuses to write
a plan when:

* the stage's N does not resolve to its frozen Problem IDs at the pinned commit;
* a variant differs from its ``compare_to`` in a factor it does not declare, or in
  any shared run setting outside its factors (model, hardware, seeds, budget...);
* a required operator value (``REQUIRED``) is still unset, unless ``--allow-missing``
  (the variant is then marked not runnable).

Nothing is launched: run the commands on the Platform (see docs/ablations.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any

import yaml

from aria_ta4_phase2.runners.run_config import load_yaml, resolve_config
from aria_ta4_phase2.tasks.putnambench import select_problems

REQUIRED = "REQUIRED"
# Settings that may differ between compared variants only through declared factors.
FACTOR_FIELDS = {
    "verifier": set(),  # code ref and verifier image, not run config fields
    "workspace": {"agent_mode"},
    "discovery": {"agent_mode", "mathlib_source_root", "mathlib_revision"},
    "submission_policy": {"agent_mode", "submission_verifier_url"},
    "incremental": {"lean_incremental_url"},
}


def _head_commit(repo: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                          check=True).stdout.strip()


def build_plan(manifest_path: Path, stage: str, sets: dict[str, str], only: list[str] | None,
               allow_missing: bool, repo: Path, out: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    stage_spec = manifest["stages"][stage]
    base = load_yaml(repo / manifest["base_config"])
    base["n"] = stage_spec["n"]
    resolved_ids = [p.problem_id for p in select_problems(base["language"], stage_spec["n"],
                                                          repo / base.get("putnambench_root", "third_party/PutnamBench"))]
    if resolved_ids != stage_spec["problem_ids"]:
        raise SystemExit(f"Stage {stage}: first {stage_spec['n']} Problems are {resolved_ids}, "
                         f"not the frozen {stage_spec['problem_ids']}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo / base.get("putnambench_root", "third_party/PutnamBench"),
                            capture_output=True, text=True).stdout.strip()
    if commit and commit != manifest["putnambench_commit"]:
        raise SystemExit(f"PutnamBench checkout is {commit}, manifest pins {manifest['putnambench_commit']}")

    variants = manifest["variants"]
    names = only or list(variants)
    configs: dict[str, dict[str, Any]] = {}
    entries: dict[str, Any] = {}
    head = _head_commit(repo)
    for name in names:
        spec = variants[name]
        values = {**base, **spec.get("overrides", {})}
        values.update({k: v for k, v in sets.items() if k in values or k in spec.get("overrides", {})})
        for field in spec.get("drop_fields", []):
            values.pop(field, None)
        missing = sorted(k for k, v in values.items() if v == REQUIRED)
        if missing and not allow_missing:
            raise SystemExit(f"Variant {name}: set {', '.join(missing)} with --set field=value")
        runnable = not missing
        if runnable and spec.get("repo_ref", "HEAD") == "HEAD":
            resolve_config(values, {})  # validate with this checkout's schema
        configs[name] = values
        ref = spec.get("repo_ref", "HEAD")
        checkout = "." if ref == "HEAD" else f".ablation-worktrees/{name}"
        config_path = str((out / f"{name}.yaml").resolve())
        run_cmd = f"python -m aria_ta4_phase2.runners.run_putnambench --config {config_path}"
        entries[name] = {
            "name": spec["name"], "repo_ref": head if ref == "HEAD" else ref, "verifier_image": spec.get("verifier_image"),
            "compare_to": spec.get("compare_to"), "factors": spec.get("factors", []), "levels": spec["levels"],
            "optional": bool(spec.get("optional")), "runnable": runnable, "missing": missing,
            "config_sha256": hashlib.sha256(yaml.safe_dump(values, sort_keys=True).encode()).hexdigest(),
            "commands": {
                "checkout": None if ref == "HEAD" else
                f"git worktree add {checkout} {ref} && git -C {checkout} submodule update --init",
                "run": f"(cd {checkout} && {run_cmd})",
                "grade": "python -m aria_ta4_phase2.runners.grade_putnambench <run_dir> --verifier-url <grader-url>",
            },
        }
    _check_comparability(manifest, entries, configs)
    plan = {"manifest": str(manifest_path), "stage": stage, "n": stage_spec["n"],
            "problem_ids": resolved_ids, "putnambench_commit": manifest["putnambench_commit"],
            "planned_at_commit": head, "grader_ref": manifest.get("grader_ref", "HEAD"), "variants": entries}
    return plan, configs


def _check_comparability(manifest, entries, configs) -> None:
    levels = manifest["factor_levels"]
    for name, entry in entries.items():
        for factor, level in entry["levels"].items():
            if level not in levels.get(factor, {}):
                raise SystemExit(f"Variant {name}: unknown level {factor}={level}")
        other = entry["compare_to"]
        if other is None or other not in entries:
            continue
        changed = {f for f in levels if entry["levels"][f] != entries[other]["levels"][f]}
        if changed != set(entry["factors"]):
            raise SystemExit(f"Variant {name} vs {other}: levels differ in {sorted(changed)}, "
                             f"declared factors {sorted(entry['factors'])}")
        allowed = set().union(*(FACTOR_FIELDS[f] for f in entry["factors"])) if entry["factors"] else set()
        mine, theirs = configs[name], configs[other]
        for field in sorted(set(mine) & set(theirs)):
            if mine[field] != theirs[field] and field not in allowed:
                raise SystemExit(f"Variant {name} vs {other}: {field} differs ({theirs[field]!r} -> "
                                 f"{mine[field]!r}) outside declared factors {entry['factors']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--stage", default="diagnostic")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                        help="Operator values, e.g. mathlib_revision=<sha> (applied where a variant uses the field)")
    parser.add_argument("--variants", help="Comma-separated subset, e.g. B,C")
    parser.add_argument("--allow-missing", action="store_true", help="Plan variants with unset REQUIRED values")
    args = parser.parse_args()
    sets = dict(item.split("=", 1) for item in args.set)
    repo = Path(__file__).resolve().parents[1]
    plan, configs = build_plan(args.manifest, args.stage, sets,
                               args.variants.split(",") if args.variants else None, args.allow_missing, repo, args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, values in configs.items():
        (args.out / f"{name}.yaml").write_text(
            f"# Ablation variant {name} ({plan['variants'][name]['name']}), stage {args.stage}; "
            f"generated by scripts/plan_ablations.py\n" + yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    for name, entry in plan["variants"].items():
        status = "ready" if entry["runnable"] else f"missing {', '.join(entry['missing'])}"
        print(f"{name} {entry['name']:<18} {status:<40} {shlex.quote(entry['commands']['run'])}", file=sys.stderr)


if __name__ == "__main__":
    main()
