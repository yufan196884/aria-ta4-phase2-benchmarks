# Trusted file-edit protocol (experimental)

Use `--agent-mode file-edit-v2` with `--mathlib-source-root /path/to/mathlib`,
`--mathlib-revision <40-character commit>` and
`--submission-verifier-url http://clean-online-verifier:8000`.
The operator must mount a dedicated read-only clean Mathlib v4.33.1 checkout
matching the exact revision in both verifier deployments, and install git and
ripgrep on the runner. No automatic remote verifier revision attestation is
implemented. The online submission verifier must be isolated from interactive
verification and the independent post-run grading service.

The agent can inspect and edit the two persistent files, search literal Mathlib
source, inspect source ranges, and check declaration types. Discovery and
submission calls are timed separately in the attempt directory. Submission
uses the existing trusted grader checks and freezes the exact accepted source.
Ordinary compiler feedback and the model's final text never confer acceptance.
The policy is trusted-pre-cap-v1; acceptance must precede both caps. A later
cap does not erase prior acceptance. The optional
`--diagnostic-candidate-grading true` grades the last recorded pre-cap candidate
separately, never counting it in the primary pass@1 numerator. The denominator
remains the selected task count. Independent post-run grading still applies.

SDK limitation: the repository uses SDK 0.2.3a3 runtime.run and runtime close;
a continuation or tool-result callback has not been verified. This implementation
uses the documented fallback of a trusted acceptance record and a prompt for
brief final confirmation. It does not guarantee early termination or automatic
continuation after a model stops prematurely. Validate those SDK capabilities
before treating the protocol as production-ready. The legacy modes retain
their existing prompts and grading semantics.

Before experiments, run the unit suite, then a small EIDF smoke demonstrating
search -> inspect -> check -> edit -> verify -> submit, rejection and recovery,
budget cancellation, and independent grading. Record the deployed Mathlib
commit, grader policy and prompt hash. Do not compare diagnostic candidate
grades to legacy primary success as if they were equivalent.
