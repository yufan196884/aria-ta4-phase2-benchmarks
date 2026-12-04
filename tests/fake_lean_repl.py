"""Stand-in for the Lean REPL's stdio protocol, for offline tests.

Requests are JSON objects separated by a blank line. A command without ``env`` is
a header (``import Broken`` fails). A body line containing ``ERR`` yields an error
at that body line; ``SLEEP`` hangs; ``CRASH`` exits. Each response echoes the
process id, how many commands this process has run, and whether
``incrementality`` was requested.
"""
import json
import os
import sys
import time


def main():
    buffer, env_count, commands = "", 0, 0
    for line in sys.stdin:
        if line.strip():
            buffer += line
            continue
        if not buffer:
            continue
        request, buffer = json.loads(buffer), ""
        cmd = request.get("cmd", "")
        commands += 1
        if "CRASH" in cmd:
            sys.exit(3)
        if "SLEEP" in cmd:
            time.sleep(60)
        if "env" not in request:
            response = {"env": env_count}
            if "import Broken" in cmd:
                response = {"messages": [{"severity": "error", "pos": {"line": 1, "column": 0},
                                          "endPos": None, "data": "unknown module prefix 'Broken'"}],
                            "env": env_count}
        else:
            messages = [{"severity": "error", "pos": {"line": i, "column": 0}, "endPos": {"line": i, "column": 3},
                         "data": f"error on body line {i}"}
                        for i, text in enumerate(cmd.split("\n"), start=1) if "ERR" in text]
            response = {"env": env_count, "messages": messages, "pid": os.getpid(), "commands": commands,
                        "incrementality": bool(request.get("incrementality"))}
        env_count += 1
        sys.stdout.write(json.dumps(response) + "\n\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
