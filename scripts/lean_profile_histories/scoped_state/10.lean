import Mathlib

set_option maxHeartbeats 400000

namespace Scratch

open Finset

local notation "𝔖" n => ∑ i ∈ range n, i

variable (n : ℕ)
variable {α : Type}

theorem gauss : 2 * (𝔖 (n + 1)) = n * (n + 1) := by
  induction n with
  | zero => simp
  | succ k ih => rw [sum_range_succ, mul_add, ih]; ring

end Scratch

theorem uses_namespace (m : ℕ) : 2 * ∑ i ∈ Finset.range (m + 1), i = m * (m + 1) := Scratch.gauss m
