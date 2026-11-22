# PutnamBench Grader (Lean 4)

The Grader is the trusted judge of a Run. It runs as a **separate command after the Run has finished**, against **its own Verifier instance**. Grading therefore neither competes with the agent's `verify_lean` calls nor counts toward task latency. This differs from Phase 1, where task latency included the LLM judge. The Grader is idempotent, so it can be re-run on a finished Run on its own, for example after a Grader fix.

```bash
# A second Kimina 4.33.1 instance, used only for grading (see docs/lean_server.md).
docker run --rm -d --name aria-lean-grader -p 127.0.0.1:8002:8000 \
  --cpus=8 --memory=16g --pids-limit=256 --cap-drop=ALL --security-opt=no-new-privileges \
  -e LEAN_SERVER_MAX_REPLS=1 -e LEAN_SERVER_MAX_REPL_MEM=64G -e LEAN_SERVER_MAX_WAIT=600 \
  aria-kimina-lean:4.33.1

python -m aria_ta4_phase2.runners.grade_putnambench <run_dir> --verifier-url http://127.0.0.1:8002
```

Options: `--grader-config` (default `configs/grader/putnambench_lean4.yaml`), `--compile-timeout-s` (overrides the config's 600 s) and `--putnambench-root` (default: the Run config's). The exit status is 1 if any Task hit a Verifier failure (`grader_error`). Such a verdict is not final, so re-run the Grader.

## What it checks

For each Task:

1. **Final submission.** This is the last fenced `lean` (or `lean4`) block in the agent's last message (`final_response`). Only `completed` Tasks have one. If it is missing, unclosed or empty, the Task gets *not Solved: no submission*.
2. **Statement check.** Comments are dropped and whitespace is normalised: any run of whitespace matches any other, and whitespace next to brackets, commas and `:` is optional. Every top-level command of the original Problem file must then appear in the submission in its original order:
   - the theorem: its header (everything before `:=`) unchanged, with any proof;
   - `*_solution`: its header unchanged (adding `noncomputable` is allowed), with any body;
   - every other original command (`import`, `open`, `set_option`, `def`, `inductive`, …): unchanged, including bodies, because the statement depends on them.

   Helper lemmas and definitions may be added. To make sure the original text still means the same thing, the Grader also rejects:
   - a scoped `open … in` attached to an original command (`set_option … in` with an allowed option is fine);
   - a new top-level `open` before the theorem;
   - a new `import`;
   - a helper declared before the theorem whose name reuses a name in the statement (it could shadow it);
   - a statement whose text appears only inside a comment or string.
3. **Banned constructs** come from the versioned config: `sorry`, `admit`, `axiom`, `native_decide`, `implemented_by`, `extern`, `unsafe`, `opaque`, metaprogramming that can bypass the kernel (`run_tac`, `#eval`, `addDecl`, …), and commands that can change how the statement elaborates (`instance`, `notation`, `macro`, `variable`, `namespace`, `section`, `local`, `attribute`, …). `set_option` is limited to resource options (`maxHeartbeats`, `maxRecDepth`, `synthInstance.*`, `linter.*`, `pp.*`), and `@[…]` is limited to `simp`, `reducible`, `irreducible` and `inline`. Words inside comments, strings and the original's own commands (e.g. `open scoped`) are not counted. Each rejection names the construct and the reason.
4. **Compile.** The submission, with `#print axioms _root_.<theorem>` appended, is compiled by the grading Verifier in the pinned Lean/Mathlib 4.33.1 environment. It is Solved only if there are no Lean errors, no `sorry`, and the theorem depends only on `propext`, `Classical.choice` and `Quot.sound`. This axiom check is a backstop for anything the text checks miss: for example, `decide +native` shows up as an extra axiom.

The agent's own `verify_lean` results are never read.

The answer is **not** compared with the reference, following the PutnamBench protocol. For answer-style Problems, the submitted `*_solution` body is recorded next to the reference answer (the comment after `*_solution` in the original file), and Solved ones are listed in `grading.json` under `answer_review` for manual review of degenerate answers.

Before grading, the Grader checks that each PutnamBench file still has the SHA-256 recorded for its Task. It refuses to grade a Run that has no `run_summary.json` (an unfinished Run; [resume](deepseek_harness.md#resuming-a-run) it first). After a resume, grade the Run again: the resume clears the previous grading.

## Outputs (in the Run directory)

`tasks.jsonl` records gain these fields (replaced on every pass):

| Field | Value |
|---|---|
| `eval_passed` | `true` if Solved (Phase 1 name) |
| `eval_score` | `1.0` or `0.0` (Phase 1 name) |
| `eval_details` | `verdict` (`solved`, `not_solved` or `grader_error`), `reason`, `message`, `grader_version`, `lean_time_s`, `axioms` (Phase 1 name) |
| `solved` | Same as `eval_passed`, but `null` for a `grader_error` |
| `submitted_solution`, `reference_solution` | Answer-style Problems only |

The `reason` values are `solved`, `no_submission`, `statement_mismatch`, `banned_construct`, `disallowed_import`, `disallowed_open`, `disallowed_set_option`, `disallowed_attribute`, `shadowing_helper`, `compile_error`, `compile_timeout`, `unexpected_axioms`, `axiom_check_missing` and `grader_error`.

`grading.json` holds the Grader version, the config's path and SHA-256, the Lean environment, the Verifier URL, the compile timeout, the timestamps, Solved out of N, task success, counts per reason, `answer_review` and the task-latency note. `metadata.json` gets `graded` (true once there are no grader errors) and a `grading` block with the version, config hash and the same note.

Every pass then (re)writes the Phase 1 `metadata_`, `metrics_` and `output-data_` files from the verdicts; see [metrics.md](metrics.md).

## Changing the Grader config

[`configs/grader/putnambench_lean4.yaml`](../configs/grader/putnambench_lean4.yaml) decides what is Solved. Bump its `version` with every change. Results record both the version and the file's SHA-256.

## Testing

`python -m unittest tests.test_grader` runs offline and includes a check that all 672 original Problems, with their `sorry`s filled in, pass the statement and banned-construct checks. Set `ARIA_GRADER_VERIFIER_URL=http://127.0.0.1:8002` to also run the live tests against a Kimina instance.
