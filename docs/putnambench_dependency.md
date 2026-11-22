# PutnamBench upstream dependency

PutnamBench is tracked as a **Git submodule**, not copied into the Python package. This keeps the original dataset and Lean source files intact while making the exact benchmark revision reproducible.

- Upstream: https://github.com/trishullab/PutnamBench
- Location: `third_party/PutnamBench/`
- Pinned upstream commit: `a635813f5edf297d928f9bd5ef8324a26bdde09c` (snapshot selected 2026-11-21)
- Lean toolchain: `leanprover/lean4:v4.33.1` (from `lean4/lean-toolchain` at this revision)
- Mathlib: `v4.33.1` (from `lean4/lakefile.lean` at this revision)

The Gitlink (submodule commit pointer) in this repository is the authoritative dataset revision. Do **not** use `git submodule update --remote` as part of a benchmark run: that would change which problems are evaluated.

## Clone or initialize on EIDF

For a fresh checkout (replace the clone URL if using HTTPS instead of SSH):

```bash
git clone --recurse-submodules git@github.com:yufan196884/aria-ta4-phase2-benchmarks.git
cd aria-ta4-phase2-benchmarks
```

For an existing checkout:

```bash
git pull --ff-only
git submodule sync --recursive
git submodule update --init --recursive
```

Confirm which dataset version is checked out:

```bash
git submodule status third_party/PutnamBench
git -C third_party/PutnamBench rev-parse HEAD
cat third_party/PutnamBench/lean4/lean-toolchain
```

The submodule commit should be `a635813f5edf297d928f9bd5ef8324a26bdde09c`; a leading `-` in `git submodule status` indicates that the submodule has not been initialized.

## Relevant paths

- `third_party/PutnamBench/lean4/src/*.lean`: official Lean 4 theorem files
- `third_party/PutnamBench/informal/putnam.json`: informal problem statements and metadata
- `third_party/PutnamBench/lean4/lakefile.lean`: pinned Mathlib dependency and project configuration
- `third_party/PutnamBench/lean4/scripts/rewrite_solutions.py`: upstream script for constructing files with known solution values substituted

These are raw upstream assets. The runner (`src/aria_ta4_phase2/runners/run_putnambench.py`) selects Problems from `lean4/src/`, and the [Grader](grader.md) (`src/aria_ta4_phase2/runners/grade_putnambench.py`) checks each Final submission against the same files.

## Benchmark-integrity precautions

- Original Lean files can contain `sorry` placeholders, including auxiliary answer definitions. Do not pass such files directly to a grader and mistake successful compilation for proof completion.
- Some theorem sources include the expected numerical answer in comments; establish a fixed policy for answer discovery versus proof-only evaluation and avoid unintended answer leakage.
- Preserve a fixed benchmark statement, import context, and answer definition when inserting the model's proposed proof. Check for missing goals, sorries, unauthorized axioms, and changed theorem statements in the **trusted final grader**, independently of the interactive Lean MCP tool. The [Grader](grader.md) does this.
- Record the submodule SHA, Lean toolchain/Mathlib versions, dataset subset, and problem IDs in benchmark metadata. Align the Kimina Lean server version with these files; see [lean_server.md](lean_server.md).

## Updating the pinned snapshot deliberately

Only update the submodule when intentionally changing the benchmark revision; review upstream changes and check Lean/Mathlib compatibility first.

```bash
git -C third_party/PutnamBench fetch origin main
git -C third_party/PutnamBench checkout <reviewed-upstream-commit-sha>
git add third_party/PutnamBench
git commit -m "Update pinned PutnamBench snapshot"
```

Any such change should also update this document and the recorded benchmark provenance. The submodule's own licensing and attribution remain upstream; see its README and license files.
