"""Attempt-local trusted records, inaccessible through the restricted file tools."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time

from aria_ta4_phase2.tools.task_workspace import atomic_write
from aria_ta4_phase2.grading.lean_grader import GraderConfig, parse_original
from aria_ta4_phase2.runners.grade_putnambench import grade_task
from aria_ta4_phase2.serving.lean_client import KiminaLeanClient

POLICY = "trusted-pre-cap-v1"
MODE = "file-edit-v2"


def digest(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


class SubmissionStore:
    def __init__(self, root):
        self.root = Path(root)

    @contextmanager
    def locked(self):
        with (self.root / "controller.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def read(self, name):
        path = self.root / name
        return json.loads(path.read_text()) if path.exists() else None

    def write(self, name, record):
        atomic_write(self.root / name, json.dumps(record, ensure_ascii=False))

    def start(self, cap_s):
        with self.locked():
            self.write("budget.json", {"deadline": time.monotonic() + cap_s})

    def stop(self, cutoff=None):
        with self.locked():
            self.write("closed.json", {"cutoff": cutoff if cutoff is not None else time.monotonic()})

    def open_at(self, stamp):
        budget = self.read("budget.json")
        closed = self.read("closed.json")
        return (budget is not None and stamp < budget["deadline"]
                and (closed is None or stamp < closed["cutoff"]))

    def candidate(self, source):
        with self.locked():
            if not self.open_at(time.monotonic()):
                return
            key = digest(source)
            path = self.root / ("candidate-" + key + ".lean")
            if not path.exists():
                atomic_write(path, source)
            stamp = time.monotonic()
            if self.open_at(stamp):
                with (self.root / "candidates.jsonl").open("a") as stream:
                    stream.write(json.dumps({"sha256": key, "stamp": stamp}) + "\n")
                    stream.flush()

    def latest_candidate(self):
        with self.locked():
            path = self.root / "candidates.jsonl"
            if not path.exists():
                return None
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            for row in reversed(rows):
                if self.open_at(row["stamp"]):
                    source = (self.root / ("candidate-" + row["sha256"] + ".lean")).read_bytes().decode()
                    if digest(source) == row["sha256"]:
                        return source
            return None

    def accepted(self, cutoff=None):
        with self.locked():
            row = self.read("accepted.json")
            if not row or not self.open_at(row["stamp"]) or (cutoff is not None and row["stamp"] >= cutoff):
                return None
            source = (self.root / "submission.lean").read_bytes().decode()
            if digest(source) != row["sha256"]:
                raise ValueError("Frozen submission hash mismatch")
            return {**row, "source": source}

    def submit(self, source, problem_id, config_path, verifier_url, timeout, compile_fn=None):
        existing = self.accepted()
        if existing:
            return {"status": "accepted", "sha256": existing["sha256"], "duplicate": True}
        with self.locked():
            if not self.open_at(time.monotonic()):
                return {"status": "rejected", "detail": "Task budget closed"}
        original = parse_original(problem_id, (self.root / "original.lean").read_bytes().decode())
        config = GraderConfig.load(Path(config_path))
        if compile_fn is None:
            client = KiminaLeanClient(verifier_url, timeout=timeout, http_timeout=timeout+30)
            compile_fn = lambda code, pid: client.verify(code, custom_id=pid)
        verdict = grade_task({"status": "completed", "agent_mode": "file-edit-v1",
                              "submitted_source": source}, original, config, compile_fn)
        if not verdict.solved:
            return {"status": "infrastructure_error" if verdict.is_grader_error else "rejected",
                    "reason": verdict.reason, "detail": verdict.message}
        with self.locked():
            existing = self.read("accepted.json")
            if existing:
                return {"status": "accepted", "sha256": existing["sha256"], "duplicate": True}
            if not self.open_at(time.monotonic()):
                return {"status": "rejected", "detail": "Validation finished after budget"}
            atomic_write(self.root / "submission.lean", source)
            stamp = time.monotonic()
            if not self.open_at(stamp):
                return {"status": "rejected", "detail": "Submission persisted after budget"}
            record = {"sha256": digest(source), "stamp": stamp,
                      "accepted_at": datetime.now(timezone.utc).isoformat(),
                      "grader_sha256": config.sha256}
            self.write("accepted.json", record)
            return {"status": "accepted", "sha256": record["sha256"]}
