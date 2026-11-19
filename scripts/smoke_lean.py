"""Basic transport and theorem-check smoke test; not a full scoring test."""
import json

from aria_ta4_phase2.serving.lean_client import KiminaLeanClient

if __name__ == "__main__":
    code = "import Mathlib\ntheorem smoke : 1 + 1 = 2 := by norm_num"
    response = KiminaLeanClient().verify(code, "smoke")
    print(json.dumps(response, indent=2, ensure_ascii=False))
    print("Inspect diagnostics and verify proof completeness before use in scoring.")
