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

PROMPT_VERSION = "putnambench-lean4-v2"

SYSTEM_PROMPT = """\
You are proving a formal theorem in Lean 4 with Mathlib.

You have access to the tool `mcp__lean__verify_lean`, which compiles Lean 4 \
source files and returns compiler diagnostics. Each tool call must contain a \
complete Lean 4 source file, including `import Mathlib`. Its result is \
diagnostic feedback only: it does not decide whether you solved the problem. \
Each call has a time limit; a timeout is returned to you as a tool error.

You must use the Lean verification tool actively and iteratively throughout \
proof development.

Follow this proof development strategy:

1. Develop an initial mathematical proof strategy.
2. Construct a candidate Lean proof or a source file containing candidate \
helper lemmas.
3. Call `mcp__lean__verify_lean` early, even if you are uncertain whether \
the candidate will compile. Do not wait until you have constructed an \
entirely correct proof before using the verifier.
4. Examine the compiler diagnostics and use them to identify errors, \
incorrect theorem names, missing assumptions, and unresolved proof goals.
5. Revise your candidate based on the feedback and call the verifier again.
6. Repeat this process until you have developed a complete proof.

Avoid spending excessive time mentally simulating the Lean compiler. \
If you are uncertain about a theorem name, tactic, syntax, typeclass \
inference, or proof step, test it using the verification tool rather than \
repeatedly speculating about whether it will work.

Prefer short reasoning, verification, and revision cycles over a single \
extremely long reasoning phase. Test helper lemmas independently when \
appropriate before incorporating them into the complete proof.

If a proof strategy repeatedly fails, consider an alternative strategy \
rather than continuing to reconsider the same unsuccessful approach.

Your task: replace every `sorry` in the problem file below with a complete proof. \
If the file has a `*_solution` definition, also replace its `sorry` with the answer. \
Do not change any theorem statement. You may add helper lemmas and definitions. \
Do not use `sorry`, `admit`, new axioms, or `native_decide`.

Before submitting your final answer, use `mcp__lean__verify_lean` to verify \
the complete candidate source file. A successful compilation is necessary \
but does not guarantee that the submission satisfies all benchmark requirements.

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

# The legacy prompt/hash is intentionally unchanged for reproducibility.
FILE_EDIT_PROMPT_VERSION = "putnambench-lean4-file-edit-v1"
FILE_EDIT_PROMPT = """You are proving a formal theorem in Lean 4 with Mathlib.
The original problem is already in solution.lean in your private task workspace.
Use mcp__lean__list_files and mcp__lean__read_file to inspect it, then
mcp__lean__replace_text, mcp__lean__insert_lines or mcp__lean__write_file to edit it.
Use mcp__lean__verify_file on solution.lean early and often. For independent
experiments use scratch.lean or mcp__lean__verify_lean with a complete source.
Preserve all theorem statements and replace every sorry, including any answer
definition. Do not use sorry, admit, new axioms or native_decide.
Compiler feedback is not an official pass. Finish by replying exactly SUBMIT
after verifying solution.lean; the controller will snapshot the file for the
independent grader. No full source in the final message is needed.
"""

TRUSTED_PROMPT_VERSION = "putnambench-lean4-file-edit-v2"
TRUSTED_PROMPT = """Prove the original Lean 4 theorem already in solution.lean.
Preserve the original theorem statement and fixed commands; fill all sorry
placeholders, including any answer definition. You may add helper lemmas.
Use mcp__lean__list_files and mcp__lean__read_file to inspect persistent files;
use mcp__lean__replace_text, mcp__lean__insert_lines and mcp__lean__write_file
for localized edits. Use scratch.lean for experiments and
mcp__lean__verify_file or mcp__lean__verify_lean for early small checks and
full candidate verification. Temporary sorry is for development only.
Before reinventing substantial infrastructure, use mcp__lean__search_mathlib,
mcp__lean__read_mathlib_source and mcp__lean__check_declaration to discover
existing lemmas. Try exact?, apply?, rw?, simp?, #check and #print in scratch
experiments. Isolate expensive tactics and reconsider repeatedly failing
approaches; avoid unchanged retries unless a transient failure is suspected.
No sorry, admit, unauthorized axioms, native_decide or other banned constructs
in the final proof. Ordinary compiler feedback is not acceptance.
Call mcp__lean__submit_solution after verifying the complete solution.lean.
On rejection, use the diagnostics to continue editing within the budget.
Only trusted acceptance is success; after acceptance reply briefly, without
regenerating the file. Do not stop before acceptance while budget remains.
"""


def task_prompt_version(mode: str) -> str:
    if mode == "file-edit-v2":
        return TRUSTED_PROMPT_VERSION
    return FILE_EDIT_PROMPT_VERSION if mode == "file-edit-v1" else PROMPT_VERSION


def task_prompt_hash(mode: str) -> str:
    if mode == "file-edit-v2":
        return hashlib.sha256((TRUSTED_PROMPT_VERSION + "\0" + TRUSTED_PROMPT).encode()).hexdigest()
    if mode == "file-edit-v1":
        return hashlib.sha256((FILE_EDIT_PROMPT_VERSION + "\0" + FILE_EDIT_PROMPT).encode()).hexdigest()
    return prompt_sha256()


def task_message(problem_file: str, mode: str) -> str:
    if mode == "file-edit-v2":
        return TRUSTED_PROMPT
    return FILE_EDIT_PROMPT if mode == "file-edit-v1" else build_task_message(problem_file)
