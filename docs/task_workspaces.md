# Isolated attempt workspaces and file editing

The default `agent_mode: full-source-v1` retains the original prompt, tool protocol
and fenced final submission. Set `--agent-mode file-edit-v1` (or the YAML field)
to enable the restricted file MCP tools. Run metadata records mode, prompt
version/hash and workspace policy. Each attempt has its own runtime and MCP
process; the existing proxy concurrency slots and session budgets are unchanged.

Layout under the run directory:

- `attempts/<task_index>/<attempt_id>/workspace/solution.lean`: initialized from
  the original problem, retained after timeout or process failure.
- `workspace/scratch.lean`: independent scratch file.
- `dsh-home/`: attempt-local SDK session storage (sibling of workspace).
- `submission.lean`: controller snapshot on a completed file-edit Task whose
  final reply is exactly SUBMIT. The independent grader still checks the source.
- `verifier-artifacts/<attempt_id>/<call_index>/`: immutable source and
  diagnostics, using the existing verifier artifact protocol.
- `superseded/resume-N/`: discarded attempt directories and verifier artifacts;
  completed and budget-exhausted attempts are retained, not retried.

Only solution.lean and scratch.lean can be accessed by the MCP file tools.
Native shell and filesystem plugins remain disabled; this is not OS-level
isolation against arbitrary local code. Read ranges are 1-based inclusive,
bounded to 16,000 UTF-8 bytes. Files are capped at 100,000 UTF-8 bytes.
Insertions are before the specified line (line count + 1 appends); replacements
require a unique exact match, including overlapping matches. Edits are atomic.
Verification sends the full captured source to Kimina; it does not eliminate
Lean re-elaboration (the optional incremental backend does, see
[incremental_lean.md](incremental_lean.md)). File tools are registered only in file-edit mode (the
MCP server's advertised tool set is the allowlist).

Every task record reports `runtime_startup_s`, elapsed time for SDK startup
(including whatever MCP initialization the SDK performs before returning).
It is excluded from the existing agent session cap but included in run wall
time. To measure real overhead, run an EIDF smoke in each mode at concurrency
1 and the intended concurrency, then summarize:

```python
import json, statistics
from pathlib import Path
rows = [json.loads(line) for line in Path("tasks.jsonl").read_text().splitlines()]
times = [r["runtime_startup_s"] for r in rows]
print("n", len(times), "median seconds", statistics.median(times), "max", max(times))
```

Actual SDK/MCP startup overhead is deployment-dependent; no live measurements
are claimed here. Trusted online submission validation and verifier-controlled
termination are separate work (#40).

Existing runs from an older checkout may fail the strict harness-patch hash
check when resumed using this revision. Resume them with their original
checkout/patch; do not bypass the reproducibility check.
