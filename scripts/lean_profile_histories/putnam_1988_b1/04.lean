import Mathlib

open Set Filter Topology

lemma pos_sub_one {a : ℤ} (ha : a ≥ 2) : a - 1 > 0 := by omega

lemma key_identity (a b : ℤ) : a * b = (a - 1) * (b - 1) + (a - 1) * 1 + (b - 1) * 1 + 1 := by ring

lemma key_identity' (a b : ℤ) : (a - 1) * (b - 1) + (a - 1) + (b - 1) + 1 = a * b := by
  nlinarith [key_identity a b]

/--
A \emph{composite} (positive integer) is a product $ab$ with $a$ and $b$ not necessarily distinct integers in $\{2,3,4,\dots\}$. Show that every composite is expressible as $xy+xz+yz+1$, with $x,y,z$ positive integers.
-/
theorem putnam_1988_b1
: ∀ a ≥ 2, ∀ b ≥ 2, ∃ x y z : ℤ, x > 0 ∧ y > 0 ∧ z > 0 ∧ a * b = x * y + x * z + y * z + 1 := by
  intro a ha b hb
  refine ⟨a - 1, b - 1, 1, pos_sub_one ha, pos_sub_one hb, by norm_num, ?_⟩
  linarith [key_identity a b]
