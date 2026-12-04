import Mathlib

abbrev putnam_1986_a1_solution : ℝ := 18

lemma sq_range {x : ℝ} (hx : x ^ 4 + 36 ≤ 13 * x ^ 2) : 4 ≤ x ^ 2 ∧ x ^ 2 ≤ 9 := by
  refine ⟨?_, ?_⟩ <;> nlinarith [sq_nonneg (x ^ 2 - 4), sq_nonneg (x ^ 2 - 9)]

lemma abs_range {x : ℝ} (hx : x ^ 4 + 36 ≤ 13 * x ^ 2) : 2 ≤ |x| ∧ |x| ≤ 3 := by
  obtain ⟨h1, h2⟩ := sq_range hx
  constructor
  · nlinarith [sq_abs x, abs_nonneg x]
  · nlinarith [sq_abs x, abs_nonneg x]

lemma f_le {x : ℝ} (hx : x ^ 4 + 36 ≤ 13 * x ^ 2) : x ^ 3 - 3 * x ≤ 18 := by
  obtain ⟨h1, h2⟩ := sq_range hx
  nlinarith [sq_nonneg (x - 3), sq_nonneg (x + 3), sq_nonneg x, mul_self_nonneg (x - 2)]
-- 18
/--
Find, with explanation, the maximum value of $f(x)=x^3-3x$ on the set of all real numbers $x$ satisfying $x^4+36 \leq 13x^2$.
-/
theorem putnam_1986_a1
    (S : Set ℝ) (f : ℝ → ℝ)
    (hS : S = {x : ℝ | x ^ 4 + 36 ≤ 13 * x ^ 2})
    (hf : f = fun x ↦ x ^ 3 - 3 * x) :
    IsGreatest
    {f x | x ∈ S}
    putnam_1986_a1_solution := by
  subst hS hf
  constructor
  · refine ⟨3, ?_, ?_⟩
    · show (3:ℝ) ^ 4 + 36 ≤ 13 * 3 ^ 2
      norm_num
    · norm_num
  · rintro y ⟨x, hx, rfl⟩
    exact f_le hx
