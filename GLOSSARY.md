# ARIA TA4 Phase 2 Benchmarking

Running open-source LLM agents on formal-maths datasets across serving engines and hardware, and measuring cost, speed, energy and quality the same way as Phase 1 (TEASBench).

## Dataset

**Problem**:
One PutnamBench theorem in one formal language, identified by its problem ID (e.g. `putnam_1962_a2`). The same Putnam question in Lean and in Coq is two different Problems.
_Avoid_: Question, theorem file, item

**Language**:
The formal proof language a Problem is written in: `lean4`, `isabelle` or `coq`.
_Avoid_: Prover, backend, formal system

**Problem selection**:
The first N Problems of one Language, ordered by problem ID.
_Avoid_: Subset, split, sample

**Solution definition**:
The answer a Problem asks for, which the agent must fill in (the `*_solution` definition) in addition to the proof.
_Avoid_: Answer abbrev

## Execution

**Run**:
One execution of the benchmark: a Problem selection, run on one model, serving engine and hardware configuration with fixed run parameters.
_Avoid_: Experiment, job, sweep

**Task**:
One agent session that attempts one Problem within a Run (pass@1: one Task per Problem).
_Avoid_: Attempt, episode, request

**Task budget**:
The limits the runner enforces on a Task: a wall-clock cap and a token cap. A Task that hits either one ends without further submission. The token cap counts generated tokens (reasoning and visible output) of all the Task's Model requests, compaction included, but not prompt tokens; it is off by default.
_Avoid_: Timeout, max tokens

**Task status**:
How a Task ended, exactly one of: `completed` (the agent finished on its own), `wall_clock_exhausted` (the wall-clock cap stopped it), `token_cap_exhausted` (its generated tokens reached the token cap), `context_exhausted` (the Harness could not fit the history in the Context window) or `error` (an infrastructure failure, such as a serving-engine 5xx, a Harness crash or an unreachable Verifier, not a model failure).
_Avoid_: Result, outcome (for this field)

**Resume**:
Re-running, from scratch, only the Tasks of a Run whose status is `error` and those that never ended. Other Tasks are kept, so a model failure is never retried. The retry count is the number of errored-Task re-runs.
_Avoid_: Retry run, rerun (for the whole Run)

**Context window**:
The maximum number of tokens a single model request may hold. It is not a Task budget, because the harness compacts history to stay under it.
_Avoid_: Token budget, max length

**Compaction**:
The harness summarising earlier history so that a Task can continue past the Context window.
_Avoid_: Truncation, summarisation

**Final submission**:
The proof in the agent's last message, in the required format. It is the only thing the Grader judges.
_Avoid_: Answer, output, best proof

**Limitation**:
A known way a Task ended that is not a clean finish, recorded next to its Task status: `max_tokens_finish` and `context_window_clamped` (a `completed` Task whose final model request was truncated at its output limit) or `context_window_exceeded` (status `context_exhausted`).
_Avoid_: Failure (for these)

**Cancelled request**:
A Model request that was sent but did not complete, because the client went away (e.g. its Task was stopped) or the engine's stream broke. It stays in the log, and its generated tokens are counted as measured or estimated, apart from completed requests' exact tokens.
_Avoid_: Failed request (that is an HTTP error)

**Deployment manifest**:
The file listing the immutable artifacts of a deployment (image digests, serving arguments, model revision, Verifier images), e.g. `deploy/eidf/pins.yaml`. The runner records it in the Run's provenance.
_Avoid_: Lock file, versions file

**Requested concurrency**:
The number of Tasks the Run is configured to execute at once.

**Peak task concurrency**:
The largest number of Tasks running at once during a Run. It is the reported operating point.
_Avoid_: Achieved concurrency (ambiguous)

**Average task concurrency**:
The sum of Task latencies divided by the Run's wall time. Cost and energy are divided across Tasks by this value.
_Avoid_: Achieved concurrency (ambiguous)

**Model request**:
One chat-completions call the harness makes to the Serving engine during a Task. Each has a request kind: `agent` (an ordinary turn) or `compaction` (a Compaction summary). The recording proxy writes one `detailed-results` row per Model request.
_Avoid_: Turn (a turn may retry), call

**Tool wait**:
The part of a Task's latency not spent in model requests, mostly Verifier calls.
_Avoid_: Idle time, CPU time

**Serving engine**:
The software that serves the model behind an OpenAI-compatible API (vLLM, SGLang).
_Avoid_: Backend, server

**Serving-engine telemetry**:
The serving engine's own Prometheus metrics, snapshotted raw before and after each runner session (and optionally at intervals) when a metrics endpoint is configured. It is extra data: the headline metrics still come from the recording proxy. A **serving-engine telemetry adapter**, chosen by the Serving engine's name, knows that engine's metric names and how it reports its context length.
_Avoid_: Engine metrics (as the source of Phase 1 metrics)

**Platform**:
Where the services run (e.g. EIDF Kubernetes, a vast.ai shell instance). The benchmark itself does not depend on it.
_Avoid_: Cluster, environment

## Verification

**Verifier**:
The service that compiles formal code for one Language (Kimina for Lean 4). The agent calls it as a tool, and its results are feedback only.
_Avoid_: Checker, Lean server (as a role name)

**Incremental session**:
An optional Verifier mode (`incremental-repl-v1`) in which one Task attempt owns a private Lean REPL that keeps Lean's elaboration snapshots between its `verify_file` checks, so unchanged leading commands are not elaborated again. Feedback only, like any Verifier; never used by the Grader.
_Avoid_: Cache, incremental grading

**Ablation variant**:
One configuration in the PutnamBench ablation plan (A–E), defined by its factor levels relative to the variant it is compared to.
_Avoid_: Experiment, arm

**Grader**:
The trusted judge outside the agent. It decides whether a Task solved its Problem against the original, unmodified statement.
_Avoid_: Verifier, evaluator, scorer

**Solved**:
A Task whose final proof the Grader accepts. Task success (%) is the fraction of Tasks in a Run that are Solved.
_Avoid_: Passed, compiled, verified
