"""PutnamBench Problem selection from the pinned submodule.

A Problem is one PutnamBench theorem in one Language; a Problem selection is
the first N Problems of that Language ordered by problem ID (see GLOSSARY.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

LANGUAGES = ("lean4", "isabelle", "coq")
IMPLEMENTED_LANGUAGES = ("lean4",)

# putnam_<year>_<section><number>, e.g. putnam_1962_a2
_PROBLEM_ID = re.compile(r"^putnam_(\d{4})_([ab])(\d+)$")
_LEAN4_SOURCE_DIR = Path("lean4") / "src"


class LanguageNotImplementedError(NotImplementedError):
    """The Language is a valid run parameter but has no Verifier/runner yet."""


@dataclass(frozen=True)
class Problem:
    problem_id: str
    language: str
    path: Path

    def read_source(self) -> str:
        """The Problem file exactly as it is on disk (no newline translation)."""
        with self.path.open(encoding="utf-8", newline="") as stream:
            return stream.read()


def check_language(language: str) -> None:
    """Fail early for unknown Languages and for reserved, unimplemented ones."""
    if language not in LANGUAGES:
        raise ValueError(f"Unknown language {language!r}; expected one of {', '.join(LANGUAGES)}")
    if language not in IMPLEMENTED_LANGUAGES:
        raise LanguageNotImplementedError(
            f"Language {language!r} is not implemented yet; only "
            f"{', '.join(IMPLEMENTED_LANGUAGES)} is currently supported"
        )


def problem_sort_key(problem_id: str) -> tuple[int, str, int]:
    match = _PROBLEM_ID.match(problem_id)
    if match is None:
        raise ValueError(f"Not a PutnamBench problem ID: {problem_id!r}")
    year, section, number = match.groups()
    return int(year), section, int(number)


def list_problems(language: str, putnambench_root: Path) -> list[Problem]:
    """All Problems of one Language, ordered by problem ID."""
    check_language(language)
    source_dir = Path(putnambench_root) / _LEAN4_SOURCE_DIR
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"PutnamBench Lean sources not found at {source_dir}; "
            "run `git submodule update --init --recursive`"
        )
    problems = [
        Problem(problem_id=path.stem, language=language, path=path)
        for path in source_dir.glob("*.lean")
        if _PROBLEM_ID.match(path.stem)  # excludes lakefile, docstring checker, etc.
    ]
    return sorted(problems, key=lambda p: problem_sort_key(p.problem_id))


def select_problems(language: str, n: int, putnambench_root: Path) -> list[Problem]:
    """The Problem selection: the first ``n`` Problems of ``language``."""
    if n < 1:
        raise ValueError("n must be positive")
    problems = list_problems(language, putnambench_root)
    if n > len(problems):
        raise ValueError(f"n={n} exceeds the {len(problems)} available {language} Problems")
    return problems[:n]
