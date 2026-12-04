"""Live checks of the incremental Lean backend against the pinned REPL (#45).

Skipped unless ARIA_LIVE_LEAN_REPL=1; run inside the verifier image:

    docker run --rm -v "$PWD:/work" -w /work -e PYTHONPATH=/work/src -e ARIA_LIVE_LEAN_REPL=1 \
        --entrypoint python3 aria-kimina-lean:4.33.1-verifier-v1 -m unittest tests.test_incremental_lean_live -v
"""
import json
import os
from pathlib import Path
import threading
import unittest

LIVE = os.environ.get("ARIA_LIVE_LEAN_REPL") == "1"
HISTORIES = Path(__file__).resolve().parents[1] / "scripts" / "lean_profile_histories"


def normalize(entry):
    if entry.get("error"):
        return {"error": entry["error"].split(" in ")[0]}
    response = entry["response"]
    return (sorted((m.get("severity"), json.dumps(m.get("pos")), m.get("data")) for m in response.get("messages") or []),
            sorted((json.dumps(s.get("pos")), s.get("goal")) for s in response.get("sorries") or []))


@unittest.skipUnless(LIVE, "set ARIA_LIVE_LEAN_REPL=1 inside the verifier image")
class LiveIncrementalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aria_ta4_phase2.serving.lean_repl import IncrementalLeanSession, repl_factory_from_env
        cls.Session = IncrementalLeanSession
        cls.factory = staticmethod(repl_factory_from_env())

    def session(self, **kwargs):
        session = self.Session(self.factory, **kwargs)
        self.addCleanup(session.close)
        return session

    def test_incremental_and_stateless_agree_on_every_fixture_revision(self):
        for history in sorted(p for p in HISTORIES.iterdir() if p.is_dir()):
            incremental, stateless = self.session(), self.session(incremental=False)
            for path in sorted(history.glob("*.lean")):
                code = path.read_text(encoding="utf-8")
                with self.subTest(file=f"{history.name}/{path.name}"):
                    self.assertEqual(normalize(incremental.check(code, 300)), normalize(stateless.check(code, 300)))

    def test_unchanged_prefix_is_reused_and_an_earlier_edit_invalidates_it(self):
        files = sorted((HISTORIES / "expensive_helper").glob("*.lean"))
        session = self.session()
        cold = session.check(files[3].read_text(), 300)["time"]
        warm = session.check(files[4].read_text(), 300)["time"]   # only the main proof changed
        edited = session.check(files[5].read_text(), 300)["time"]  # comment above the expensive lemma
        self.assertLess(warm, cold / 3)
        self.assertGreater(edited, warm * 3)

    def test_no_state_leaks_between_sessions(self):
        a, b = self.session(), self.session()
        defined = "import Mathlib\nnotation \"⟪\" x \"⟫\" => x + 1\ndef aria_secret : ℕ := 41\n"
        self.assertEqual(normalize(a.check(defined, 120))[0], [])
        probe = "import Mathlib\nexample : aria_secret = 41 := rfl\nexample : ⟪(1 : ℕ)⟫ = 2 := rfl\n"
        errors = [m for m in normalize(b.check(probe, 120))[0] if m[0] == "error"]
        self.assertTrue(errors, "a fresh session must not see another session's declarations")
        # Within a session, a later file does not inherit commands removed from the file either.
        errors = [m for m in normalize(a.check(probe, 120))[0] if m[0] == "error"]
        self.assertTrue(errors)

    def test_timeout_restarts_cleanly_and_agrees_afterwards(self):
        expensive = (HISTORIES / "expensive_helper" / "04.lean").read_text()
        session = self.session()
        timed_out = session.check(expensive, 2)
        self.assertRegex(timed_out["error"], r"^Lean REPL command timed out\b")
        recovered = session.check(expensive, 300)
        self.assertEqual(recovered["verifier_stats"]["restart_reason"], "timeout")
        self.assertEqual(normalize(recovered), normalize(self.session(incremental=False).check(expensive, 300)))

    def test_http_service_end_to_end(self):
        from aria_ta4_phase2.serving.incremental_lean_server import SessionPool, serve
        from aria_ta4_phase2.serving.lean_client import IncrementalLeanClient
        pool = SessionPool(self.factory, max_sessions=2, idle_ttl_s=600, max_rss_bytes=None, max_checks=None,
                           max_timeout_s=300)
        server = serve(pool, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(pool.close_all)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = IncrementalLeanClient(f"http://127.0.0.1:{server.server_address[1]}", timeout=300)
        self.addCleanup(client.close)
        files = sorted((HISTORIES / "putnam_1988_b1").glob("*.lean"))
        results = [client.verify(f.read_text())["results"][0] for f in files]
        self.assertEqual([r["verifier_stats"]["backend"] for r in results], ["incremental-repl-v1"] * len(files))
        self.assertEqual(len({r["verifier_stats"]["repl_id"] for r in results}), 1)


if __name__ == "__main__":
    unittest.main()
