"""Trusted PutnamBench Lean 4 Grader: checks one Final submission against its Problem.

The Grader decides Solved from the Final submission alone, never from the
agent's ``verify_lean`` feedback:

1. Final submission: the last fenced ``lean`` block of the agent's last message.
2. Statement check: every top-level command of the original file must appear,
   in order, after normalising whitespace and dropping comments. The theorem
   and ``*_solution`` keep their headers (everything before ``:=``) but may
   change their bodies. Other original commands (``import``, ``open``,
   ``def``, ``inductive``, ...) stay exactly as they are. Nothing may be
   attached to them with ``... in``, no new top-level ``open`` or import may
   come before the theorem, and helper declarations may not reuse a name that
   the statement mentions.
3. Banned constructs come from a versioned Grader config.
4. The submission is compiled by the grading Verifier with
   ``#print axioms _root_.<theorem>`` appended. Solved needs no Lean error and
   only the allowed axioms.

The answer is not compared with the reference (PutnamBench protocol); the
submitted ``*_solution`` body is returned next to the reference for review.
"""
from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import hashlib
from pathlib import Path
import re
from typing import Any, Optional

import yaml

# Reasons recorded in eval_details["reason"].
SOLVED = "solved"
NO_SUBMISSION = "no_submission"
STATEMENT_MISMATCH = "statement_mismatch"
BANNED_CONSTRUCT = "banned_construct"
DISALLOWED_IMPORT = "disallowed_import"
DISALLOWED_OPEN = "disallowed_open"
DISALLOWED_SET_OPTION = "disallowed_set_option"
DISALLOWED_ATTRIBUTE = "disallowed_attribute"
SHADOWING_HELPER = "shadowing_helper"
COMPILE_ERROR = "compile_error"
COMPILE_TIMEOUT = "compile_timeout"
UNEXPECTED_AXIOMS = "unexpected_axioms"
AXIOM_CHECK_MISSING = "axiom_check_missing"
GRADER_ERROR = "grader_error"  # infrastructure: the grading Verifier failed; re-run the Grader

MAX_DETAIL_CHARS = 4000

_IDENT_CHAR = r"[\w.'!?]"
# An identifier or `#command`; components are split on '.'.
_TOKEN = re.compile(r"#?[^\W\d][\w'!?]*(?:\.[^\W\d][\w'!?]*)*")
# Lines of the trusted original that start a new top-level command.
_COMMAND_KEYWORDS = (
    "import", "open", "set_option", "theorem", "lemma", "def", "abbrev", "noncomputable",
    "inductive", "structure", "private", "protected", "instance", "example", "universe",
)
_ORIGINAL_COMMAND_START = re.compile(r"^(?:%s)\b|^@\[" % "|".join(_COMMAND_KEYWORDS))
# Anything that can start a top-level command in a submission (for boundaries).
_COMMAND_START = re.compile(
    r"(?:@\[|#[A-Za-z_]+|(?:%s|mutual|end|class|axiom|opaque|attribute|variable|namespace|section|"
    r"notation|macro|syntax|elab|macro_rules|elab_rules|local|scoped|export|initialize|"
    r"infix|infixl|infixr|prefix|postfix|unsafe|partial|nonrec|termination_by|decreasing_by)"
    r"(?![\w.'!?]))" % "|".join(_COMMAND_KEYWORDS))
_DECL_NAME = re.compile(
    r"(?<![\w.'!?])(?:theorem|lemma|def|abbrev|inductive|structure|instance|opaque)\s+([^\s:({\[]+)")


@dataclass(frozen=True)
class GraderConfig:
    version: str
    lean_environment: str
    compile_timeout_s: float
    banned_tokens: dict[str, str]
    allowed_set_options: tuple[str, ...]
    allowed_attributes: tuple[str, ...]
    allowed_axioms: tuple[str, ...]
    sha256: str

    @classmethod
    def load(cls, path: Path) -> "GraderConfig":
        raw = Path(path).read_bytes()
        data = yaml.safe_load(raw)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: Grader config must be a YAML mapping")
        try:
            config = cls(
                version=str(data["version"]),
                lean_environment=str(data["lean_environment"]),
                compile_timeout_s=float(data["compile_timeout_s"]),
                banned_tokens={str(k): str(v) for k, v in data["banned_tokens"].items()},
                allowed_set_options=tuple(map(str, data["allowed_set_options"])),
                allowed_attributes=tuple(map(str, data["allowed_attributes"])),
                allowed_axioms=tuple(map(str, data["allowed_axioms"])),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        except (KeyError, AttributeError, TypeError) as exc:
            raise ValueError(f"{path}: invalid Grader config: {exc!r}") from exc
        if config.compile_timeout_s <= 0:
            raise ValueError(f"{path}: compile_timeout_s must be positive")
        return config


@dataclass(frozen=True)
class Verdict:
    solved: bool
    reason: str
    message: str
    submitted_solution: Optional[str] = None
    lean_time_s: Optional[float] = None
    axioms: Optional[list[str]] = None

    @property
    def is_grader_error(self) -> bool:
        return self.reason == GRADER_ERROR


def not_solved(reason: str, message: str, **kwargs: Any) -> Verdict:
    return Verdict(False, reason, f"not Solved: {message}"[:MAX_DETAIL_CHARS], **kwargs)


# --------------------------------------------------------------------------- text

def strip_comments(source: str, blank_strings: bool = False) -> str:
    """Remove Lean comments (``--`` and nested ``/- -/``, docstrings included).

    Newlines are kept so line structure survives. With ``blank_strings``,
    string literal contents are removed too (``"..."`` becomes ``""``), so
    nothing hidden in a string can match a statement or banned token.
    """
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        c = source[i]
        if source.startswith("--", i):
            while i < n and source[i] != "\n":
                i += 1
        elif source.startswith("/-", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if source.startswith("/-", i):
                    depth, i = depth + 1, i + 2
                elif source.startswith("-/", i):
                    depth, i = depth - 1, i + 2
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
        elif c == '"':
            j = i + 1
            while j < n and source[j] != '"':
                j += 2 if source[j] == "\\" else 1
            literal = source[i:j + 1]
            out.append('""' if blank_strings else literal)
            i = j + 1
        elif c == "'" and (i == 0 or not re.match(_IDENT_CHAR, source[i - 1])):
            # Char literal such as '"' or '\n' (an apostrophe after an identifier is part of it).
            match = re.match(r"'(?:\\.[^']*|[^'\\])'", source[i:])
            literal = match.group(0) if match else c
            out.append(literal)
            i += len(literal)
        else:
            out.append(c)
            i += 1
    return "".join(out)


def normalise_whitespace(text: str) -> str:
    return " ".join(text.split())


# Whitespace next to these never changes how Lean splits tokens, so it is optional there.
_SPACING_PUNCT = set("()[]{}⟨⟩,:")


def _ws_pattern(text: str) -> str:
    """Regex matching ``text`` up to whitespace: any run of whitespace between words,
    and optional whitespace next to brackets, commas and ``:`` (never inside ``:=`` or ``::``)."""
    words = text.split()
    parts: list[str] = []
    for w, word in enumerate(words):
        if w:
            optional = words[w - 1][-1] in _SPACING_PUNCT or word[0] in _SPACING_PUNCT
            parts.append(r"\s*" if optional and not _joins_token(words[w - 1][-1], word[0]) else r"\s+")
        for i, char in enumerate(word):
            if i and (char in _SPACING_PUNCT or word[i - 1] in _SPACING_PUNCT) \
                    and not _joins_token(word[i - 1], char):
                parts.append(r"\s*")
            parts.append(re.escape(char))
    return "".join(parts)


def _joins_token(left: str, right: str) -> bool:
    """Whether spacing between ``left`` and ``right`` matters (``:=``, ``::``)."""
    return left == ":" and right in ":="


def _identifier_components(text: str) -> set[str]:
    return {part for token in _TOKEN.findall(text) for part in token.split(".")}


# --------------------------------------------------------------------------- submission

_FENCE = re.compile(r"^\s*(`{3,})\s*([^\s`]*)\s*$")


def extract_final_submission(last_message: Optional[str]) -> Optional[str]:
    """The last fenced ``lean`` (or ``lean4``) block, or None if missing or malformed."""
    if not isinstance(last_message, str):
        return None
    blocks: list[tuple[str, Optional[str]]] = []  # (language, body or None if unclosed)
    lines = last_message.splitlines()
    i = 0
    while i < len(lines):
        match = _FENCE.match(lines[i])
        if not match:
            i += 1
            continue
        fence, language = match.group(1), match.group(2).lower()
        body: list[str] = []
        i += 1
        closed = False
        while i < len(lines):
            close = _FENCE.match(lines[i])
            if close and close.group(2) == "" and len(close.group(1)) >= len(fence):
                closed = True
                break
            body.append(lines[i])
            i += 1
        blocks.append((language, "\n".join(body) + "\n" if closed else None))
        i += 1
    lean_blocks = [body for language, body in blocks if language in ("lean", "lean4")]
    if not lean_blocks or lean_blocks[-1] is None or not lean_blocks[-1].strip():
        return None
    return lean_blocks[-1]


# --------------------------------------------------------------------------- original

@dataclass(frozen=True)
class OriginalCommand:
    kind: str  # "theorem" | "solution" | "fixed"
    text: str  # the part that must be kept, comments removed
    label: str


@dataclass(frozen=True)
class OriginalProblem:
    problem_id: str
    commands: tuple[OriginalCommand, ...]
    imports: frozenset[str]
    statement_names: frozenset[str]  # identifier components used by the kept parts
    reference_solution: Optional[str]

    @property
    def is_answer_style(self) -> bool:
        return any(c.kind == "solution" for c in self.commands)


_PROOF_TAIL = re.compile(r":=\s*(?:by\s+)?sorry\s*$")


def parse_original(problem_id: str, source: str) -> OriginalProblem:
    """Split the trusted original file into the commands a submission must keep."""
    stripped = strip_comments(source)
    chunks: list[list[str]] = []
    for line in stripped.splitlines():
        if _ORIGINAL_COMMAND_START.match(line) or not chunks:
            chunks.append([line])
        else:
            chunks[-1].append(line)
    commands: list[OriginalCommand] = []
    imports: set[str] = set()
    solution_name = problem_id + "_solution"
    for chunk in chunks:
        text = "\n".join(chunk).strip()
        if not text:
            continue
        words = text.split()
        declared = re.match(r"(?:noncomputable\s+)?(\w+)\s+([^\s:({\[]+)", text)
        names = list(declared.groups()) if declared else []
        tail = _PROOF_TAIL.search(text)
        if len(names) >= 2 and names[0] == "theorem" and names[1] == problem_id:
            if tail is None:
                raise ValueError(f"{problem_id}: theorem does not end with `:= sorry`")
            commands.append(OriginalCommand("theorem", text[:tail.start()].strip(), f"theorem {problem_id}"))
        elif len(names) >= 2 and names[0] in ("abbrev", "def") and names[1] == solution_name:
            if tail is None:
                raise ValueError(f"{problem_id}: {solution_name} does not end with `:= sorry`")
            header = re.sub(r"^noncomputable\s+", "", text[:tail.start()].strip())
            commands.append(OriginalCommand("solution", header, solution_name))
        else:
            if words[0] == "import":
                imports.update(words[1:])
            commands.append(OriginalCommand("fixed", text, " ".join(words[:2])))
    if sum(c.kind == "theorem" for c in commands) != 1:
        raise ValueError(f"{problem_id}: expected exactly one theorem {problem_id}")
    statement_names = set()
    for command in commands:
        if command.kind != "fixed" or not command.text.startswith(("import", "open", "set_option")):
            statement_names |= _identifier_components(command.text)
    statement_names -= set(_COMMAND_KEYWORDS) | {problem_id, solution_name}
    return OriginalProblem(problem_id, tuple(commands), frozenset(imports),
                           frozenset(statement_names), reference_solution(source, solution_name))


def reference_solution(source: str, solution_name: str) -> Optional[str]:
    """The reference answer: the ``--`` comment right after the ``*_solution`` definition."""
    lines = source.splitlines()
    for i, line in enumerate(lines):
        if re.match(rf"^(?:noncomputable\s+)?(?:abbrev|def)\s+{re.escape(solution_name)}\b", line):
            j = i
            while j < len(lines) and not re.search(r"\bsorry\s*$", lines[j]):
                j += 1
            answer = []
            for k in range(j + 1, len(lines)):
                if not lines[k].startswith("--"):
                    break
                answer.append(lines[k][2:].strip())
            return "\n".join(answer) or None
    return None


# --------------------------------------------------------------------------- checks

def _token_spans(text: str):
    for match in _TOKEN.finditer(text):
        # Skip the tail of a numeric literal (e.g. `2e5`); a token after `.` is still checked,
        # so dot notation such as `(env).addDecl` cannot hide a banned name.
        if match.start() and re.match(r"[\w'!?]", text[match.start() - 1]):
            continue
        yield match


def check_banned(code: str, config: GraderConfig) -> Optional[Verdict]:
    for match in _token_spans(code):
        token = match.group(0)
        for part in [token] + token.split("."):
            if part in config.banned_tokens:
                return not_solved(BANNED_CONSTRUCT,
                                  f"banned construct `{part}` ({config.banned_tokens[part]})")
    for match in re.finditer(r"(?<![\w.'!?])set_option\s+([^\s]+)", code):
        name = match.group(1)
        if not any(fnmatch.fnmatchcase(name, pattern) for pattern in config.allowed_set_options):
            return not_solved(DISALLOWED_SET_OPTION, f"set_option `{name}` is not allowed")
    for match in re.finditer(r"@\[([^\]]*)\]", code):
        for item in match.group(1).split(","):
            words = item.split()
            name = words[0] if words else ""
            if name not in config.allowed_attributes:
                return not_solved(DISALLOWED_ATTRIBUTE, f"attribute `@[{item.strip()}]` is not allowed")
    return None


def _strip_allowed_prefixes(text: str) -> str:
    """Drop trailing ``@[...]`` and ``set_option ... in`` (both checked elsewhere)."""
    while True:
        new = re.sub(r"@\[[^\]]*\]\s*$", "", text).rstrip()
        new = re.sub(r"(?<![\w.'!?])set_option\s+\S+\s+\S+\s+in$", "", new).rstrip()
        new = re.sub(r"(?<![\w.'!?])(?:noncomputable|protected)$", "", new).rstrip()
        if new == text:
            return text
        text = new


def check_statement(code: str, original: OriginalProblem,
                    ) -> tuple[Optional[Verdict], Optional[str], list[tuple[int, int]]]:
    """Statement check on the comment-free submission.

    Returns (rejection, submitted solution body, spans of the kept original parts).
    """
    spans: list[tuple[OriginalCommand, int, int]] = []
    cursor = 0
    for command in original.commands:
        pattern = _ws_pattern(command.text)
        if command.kind == "solution":
            pattern = r"(?:noncomputable\s+)?" + pattern + r"\s*:="
        elif command.kind == "theorem":
            pattern += r"\s*:="
        else:
            # A kept command must end where a new command (or the file) starts.
            pattern += r"(?=\s*(?:$|%s))" % _COMMAND_START.pattern
        match = re.compile(r"(?:^|(?<=\s))" + pattern).search(code, cursor)
        if match is None:
            what = "theorem statement" if command.kind == "theorem" else f"`{command.label}`"
            return not_solved(STATEMENT_MISMATCH,
                              f"{what} is missing or changed (compared after normalising whitespace)"), None, []
        before = _strip_allowed_prefixes(code[:match.start()].rstrip())
        if re.search(r"(?<![\w.'!?])in$", before):
            return not_solved(DISALLOWED_OPEN, f"a scoped `... in` command is attached to `{command.label}`"), None, []
        spans.append((command, match.start(), match.end()))
        cursor = match.end()

    theorem_start = next(start for command, start, _ in spans if command.kind == "theorem")
    kept_opens = [(start, end) for command, start, end in spans if command.text.startswith("open")]
    for match in re.finditer(r"(?<![\w.'!?])open(?![\w.'!?])", code):
        if match.start() >= theorem_start or any(s <= match.start() < e for s, e in kept_opens):
            continue
        rest_of_line = code[match.end():].split("\n", 1)[0]
        if not re.search(r"(?<![\w.'!?])in(?![\w.'!?])", rest_of_line):
            return not_solved(DISALLOWED_OPEN, "new top-level `open` before the theorem statement"), None, []

    for match in re.finditer(r"(?<![\w.'!?])import\s+(\S+)", code):
        if match.group(1) not in original.imports:
            return not_solved(DISALLOWED_IMPORT, f"new import `{match.group(1)}`"), None, []

    kept = [(start, end) for _, start, end in spans]
    for match in _DECL_NAME.finditer(code):
        if match.start() >= theorem_start or any(s <= match.start() < e for s, e in kept):
            continue
        name = match.group(1)
        clash = {part for part in name.split(".")} & original.statement_names
        if clash:
            return not_solved(SHADOWING_HELPER,
                              f"helper `{name}` reuses `{sorted(clash)[0]}`, a name in the statement"), None, []

    submitted = None
    for command, _, end in spans:
        if command.kind == "solution":
            submitted = _definition_body(code, end)
    return None, submitted, kept


def _definition_body(code: str, start: int) -> str:
    """Body of a definition from just after its ``:=`` to the next top-level command."""
    lines = code[start:].split("\n")
    body = [lines[0]]
    for line in lines[1:]:
        if line[:1].strip() and _COMMAND_START.match(line):
            break
        body.append(line)
    return "\n".join(body).strip()


def precheck(problem_id: str, original: OriginalProblem, submission: Optional[str],
             config: GraderConfig) -> tuple[Optional[Verdict], Optional[str]]:
    """All checks before compiling; returns (rejection or None, submitted solution body)."""
    if submission is None:
        return not_solved(NO_SUBMISSION, "no submission"), None
    code = strip_comments(submission, blank_strings=True)
    rejection, submitted, kept = check_statement(code, original)
    if rejection is None:
        # The original's own commands may use otherwise banned words (e.g. `open scoped`).
        for start, end in kept:
            code = code[:start] + re.sub(r"\S", " ", code[start:end]) + code[end:]
        rejection = check_banned(code, config)
    if rejection is not None:
        return Verdict(rejection.solved, rejection.reason, rejection.message, submitted), submitted
    return None, submitted


def compile_source(submission: str, problem_id: str) -> tuple[str, int]:
    """The code sent to the grading Verifier and the (1-based) line of the axiom check."""
    code = submission.rstrip("\n") + "\n\n"
    line = code.count("\n") + 1
    return code + f"#print axioms _root_.{problem_id}\n", line


_AXIOMS = re.compile(r"depends on axioms:\s*\[(.*)\]", re.S)


def judge_compilation(response: dict[str, Any], problem_id: str, axiom_line: int,
                      config: GraderConfig, submitted: Optional[str]) -> Verdict:
    """Verdict from Kimina's ``/verify`` response for the compiled submission."""
    results = response.get("results")
    if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
        return Verdict(False, GRADER_ERROR, f"unexpected Verifier response: {str(response)[:MAX_DETAIL_CHARS]}")
    entry = results[0]
    if entry.get("error"):
        error = str(entry["error"])
        if "timed out" in error.lower() or "timeout" in error.lower():
            return not_solved(COMPILE_TIMEOUT, f"compilation timed out ({error})", submitted_solution=submitted)
        return Verdict(False, GRADER_ERROR, f"Verifier error: {error}"[:MAX_DETAIL_CHARS])
    data = entry.get("response")
    if not isinstance(data, dict):
        return Verdict(False, GRADER_ERROR, f"unexpected Verifier response: {str(entry)[:MAX_DETAIL_CHARS]}")
    messages = [m for m in data.get("messages") or [] if isinstance(m, dict)]
    lean_time = data.get("time") if isinstance(data.get("time"), (int, float)) else None
    errors = [m for m in messages if str(m.get("severity", "")).lower() == "error"]
    if errors:
        detail = "; ".join(f"line {(m.get('pos') or {}).get('line')}: {m.get('data')}" for m in errors[:5])
        return not_solved(COMPILE_ERROR, f"Lean errors: {detail}", submitted_solution=submitted,
                          lean_time_s=lean_time)
    if data.get("sorries"):
        return not_solved(BANNED_CONSTRUCT, "banned construct `sorry` (incomplete proof)",
                          submitted_solution=submitted, lean_time_s=lean_time)
    axioms = None
    for message in messages:
        if (message.get("pos") or {}).get("line") != axiom_line:
            continue
        text = str(message.get("data", ""))
        if "does not depend on any axioms" in text:
            axioms = []
        else:
            found = _AXIOMS.search(text)
            if found:
                axioms = [a.strip() for a in found.group(1).split(",") if a.strip()]
    if axioms is None:
        return not_solved(AXIOM_CHECK_MISSING, "`#print axioms` for the theorem produced no result",
                          submitted_solution=submitted, lean_time_s=lean_time)
    extra = [a for a in axioms if a not in config.allowed_axioms]
    if extra:
        return not_solved(UNEXPECTED_AXIOMS, f"depends on disallowed axioms: {', '.join(extra)}",
                          submitted_solution=submitted, lean_time_s=lean_time, axioms=axioms)
    return Verdict(True, SOLVED, "Solved", submitted, lean_time, axioms)
