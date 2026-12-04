import Mathlib

open Topology Filter


-- Sanity  computation an agent left in the file: expensive simp unrolling.
set_option maxRecDepth 100000 in
lemma sum_squares_check : ∑ i ∈ Finset.range 300, i ^ 2 = 8955050 := by
  simp [Finset.sum_range_succ]

lemma swap_once {S : Type*} [Mul S] (hS : ∀ a b : S, (a * b) * a = b) (a b : S) :
    (b * a) * b = a := hS b a
/--
Consider a set $S$ and a binary operation $*$, i.e., for each $a,b\in S$, $a*b\in S$.  Assume $(a*b)*a=b$ for all $a,b\in S$.  Prove that $a*(b*a)=b$ for all $a,b\in S$.
-/
theorem putnam_2001_a1
(S : Type*)
[Mul S]
(hS : ∀ a b : S, (a * b) * a = b)
: ∀ a b : S, a * (b * a) = b := by
  intro a b
  have h := hS (b * a) b
  rwa [swap_once hS a b] at h
