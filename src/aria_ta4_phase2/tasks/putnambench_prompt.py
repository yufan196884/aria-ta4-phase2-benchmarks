"""Fixed, versioned prompt for PutnamBench Lean 4 Tasks.

Changing SYSTEM_PROMPT or the task-message layout changes the prompt hash and
MUST be accompanied by a new PROMPT_VERSION.

The DeepSeek Harness SDK exposes no documented per-run system-prompt
parameter, so the system prompt is delivered at the start of the Task message,
followed by the Problem file verbatim. No text from informal/putnam.json is
ever added.
"""
from __future__ import annotations

import hashlib

PROMPT_VERSION = "putnambench-lean4-v1"

SYSTEM_PROMPT = """\
You are proving a formal theorem in Lean 4 with Mathlib.

You have one tool, `mcp__lean__verify_lean`. Call it with a complete Lean 4 source file \
(including `import Mathlib`) and it returns the compiler's messages. Its result \
is feedback only: it does not decide whether you solved the problem. Each call \
has a time limit; a timeout is returned to you as a tool error.

Your task: replace every `sorry` in the problem file below with a complete proof. \
If the file has a `*_solution` definition, also replace its `sorry` with the answer. \
Do not change any theorem statement. You may add helper lemmas and definitions. \
Do not use `sorry`, `admit`, new axioms, or `native_decide`.

Final submission: your last message must contain exactly one fenced code block \
tagged `lean` that holds the complete Lean 4 file (imports, any helper lemmas, \
the `*_solution` definition if there is one, and the theorem with its proof). \
Only that block in your last message is graded.
"""

_TASK_MESSAGE_TEMPLATE = "{system_prompt}\n----- BEGIN PROBLEM FILE -----\n{problem_file}\n----- END PROBLEM FILE -----\n"


def build_task_message(problem_file: str) -> str:
    """The full message for one Task: system prompt plus the unchanged Problem file."""
    return _TASK_MESSAGE_TEMPLATE.format(system_prompt=SYSTEM_PROMPT, problem_file=problem_file)


def prompt_sha256() -> str:
    """Hash of the prompt template (system prompt and message layout)."""
    payload = PROMPT_VERSION + "\0" + SYSTEM_PROMPT + "\0" + _TASK_MESSAGE_TEMPLATE
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
