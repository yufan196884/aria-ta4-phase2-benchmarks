"""Bounded read-only source discovery from an operator-provisioned checkout."""
from pathlib import Path
import re
import subprocess

PIN = "v4.33.1"
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*")
MODULE = re.compile(r"Mathlib(?:\.[A-Za-z_][A-Za-z0-9_]*)+")


class MathlibSource:
    def __init__(self, root, expected_revision):
        self.root = Path(root).resolve()
        if not (self.root / "Mathlib").is_dir() or not expected_revision:
            raise ValueError("Mathlib source or expected revision unavailable")
        def git(*args):
            return subprocess.run(["git", "-C", str(self.root), *args], check=True,
                                  capture_output=True, text=True, timeout=5).stdout.strip()
        if git("rev-parse", "--show-toplevel") != str(self.root):
            raise ValueError("Mathlib root must be a dedicated checkout")
        self.revision = git("rev-parse", "HEAD")
        if (not re.fullmatch(r"[0-9a-f]{40}", expected_revision)
                or self.revision != expected_revision or git("rev-parse", PIN+"^{commit}") != self.revision
                or git("status", "--porcelain", "--untracked-files=all")):
            raise ValueError("Mathlib checkout does not match pinned clean revision")

    def search(self, query, max_results=20):
        if not query.strip() or len(query) > 200 or "\n" in query or "\x00" in query:
            raise ValueError("Use a nonempty single-line literal query of at most 200 characters")
        if not 1 <= max_results <= 20:
            raise ValueError("max_results must be 1..20")
        # Limit the entire result stream, not just the matches per file.
        result = subprocess.run(["rg", "--no-config", "--no-follow", "--json", "--fixed-strings",
                                 "--glob", "*.lean", "--max-columns", "500", "--max-count", str(max_results),
                                 "--", query, "Mathlib"], cwd=self.root, capture_output=True,
                                text=True, timeout=5)
        if result.returncode not in (0, 1):
            raise ValueError("Mathlib search failed")
        import json
        matches = []
        for line in result.stdout.splitlines():
            row = json.loads(line)
            if row["type"] == "match":
                data = row["data"]
                path = data["path"]["text"]
                matches.append({"module": path[:-5].replace("/", "."),
                                "line": data["line_number"], "excerpt": data["lines"]["text"][:500]})
                if len(matches) == max_results:
                    break
        return {"revision": self.revision, "matches": matches}

    def read(self, module, start_line, end_line):
        if not MODULE.fullmatch(module) or not 1 <= start_line <= end_line or end_line-start_line >= 100:
            raise ValueError("Invalid module or range (maximum 100 lines)")
        path = self.root / (module.replace(".", "/") + ".lean")
        if path.resolve() != path or not path.is_file():
            raise ValueError("Unknown or linked module")
        import itertools
        with path.open(encoding="utf-8") as stream:
            lines = list(itertools.islice(stream, start_line-1, end_line))
        return {"module": module, "start_line": start_line, "end_line": start_line+len(lines)-1,
                "revision": self.revision, "content": "".join(lines)[:16000]}


def declaration_code(name):
    if not NAME.fullmatch(name) or len(name) > 200 or ".." in name or name.endswith("."):
        raise ValueError("Use a single qualified Lean declaration name")
    return "import Mathlib\n#check " + name + "\n"
