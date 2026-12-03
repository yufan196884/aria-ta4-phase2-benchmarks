"""CPU-only acceptance probe for a dedicated, single-REPL ARIA verifier."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from uuid import uuid4

from aria_ta4_phase2.serving.lean_client import KiminaLeanClient, LeanServerError
from aria_ta4_phase2.tools.lean_mcp_server import inspect_verification

VALID = "import Mathlib\ntheorem probe_valid : True := by trivial"
FAIL = "import Mathlib\ntheorem probe_fail : False := by trivial"
SORRY = "import Mathlib\ntheorem probe_sorry : True := by sorry"
SLOW = "import Mathlib\n#eval IO.sleep 60000"


def measure(url, label, code, *, trees=False, limit=120):
    client = KiminaLeanClient(url, timeout=limit, http_timeout=limit + 30, debug_infotree=trees)
    call_id = uuid4().hex
    start = time.monotonic()
    try:
        raw = client.verify(code, custom_id=call_id)
        result = inspect_verification(code, raw)
    except LeanServerError as exc:
        result = {"status": "tool_error", "error_type": exc.error_type, "detail": str(exc)}
        raw = exc.raw
    row = dict(label=label, call_id=call_id, infotree=trees, compile_timeout_s=limit,
               latency_s=time.monotonic() - start, response_bytes=client.response_bytes,
               result=result, raw=raw)
    print(json.dumps(row), flush=True)
    return result.get("error_type") or result["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--replay", type=Path, help="Only replay this exact candidate file")
    parser.add_argument("--timeout", type=int, default=120, help="Replay compile budget")
    args = parser.parse_args()
    if args.replay:
        measure(args.url, "replay", args.replay.read_bytes().decode(), limit=args.timeout)
        return
    failures = []

    def check(label, code, expected, **kwargs):
        actual = measure(args.url, label, code, **kwargs)
        if actual != expected:
            failures.append((label, expected, actual))

    check("warm", VALID, "no_reported_errors")
    # Force a new import header on the single worker, then restore the Mathlib header.
    check("cold", VALID.replace("import Mathlib", "import Mathlib\nimport Lean"), "no_reported_errors")
    check("warm-before-timeout", VALID, "no_reported_errors")
    with ThreadPoolExecutor(max_workers=1) as pool:
        slow = pool.submit(check, "slow", SLOW, "compile_timeout", limit=20)
        time.sleep(2)
        check("pool-saturated", VALID, "pool_unavailable")
        slow.result()
    check("recovery", VALID, "no_reported_errors")
    # Counterbalance order across repetitions. Keep every observation, including errors.
    for order in [(False, True), (True, False)]:
        for label, code, status in [("valid", VALID, "no_reported_errors"),
                                    ("failed", FAIL, "lean_error"), ("sorry", SORRY, "incomplete")]:
            for trees in order:
                check(label, code, status, trees=trees)
    if failures:
        raise SystemExit(f"Unexpected outcomes: {failures}")


if __name__ == "__main__":
    main()
