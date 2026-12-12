-- Arithmetic model only. Rust and Metal executions are outside this theorem.
import Init.Omega

namespace LoopSlots

-- 24 physical layers, repeated layers [6,18), one extra 12-slot block per pass.
def capacity (depth : Nat) := 24 + (depth - 1) * 12
def slot (pass ip : Nat) :=
  if pass = 0 ∨ ip < 6 ∨ 18 ≤ ip then ip else 24 + (pass - 1) * 12 + (ip - 6)

theorem fits {d p i : Nat} (hp : p < d) (hi : i < 24) : slot p i < capacity d := by
  unfold slot capacity
  split <;> omega

theorem noAlias {p q i j : Nat} (hi : 6 ≤ i ∧ i < 18) (hj : 6 ≤ j ∧ j < 18)
    (same : slot p i = slot q j) : p = q ∧ i = j := by
  unfold slot at same
  split at same <;> split at same <;> omega

-- The opt-in second-pass remap and skip-pass-0 schedule both need a third block.
example : slot 2 6 = 36 ∧ capacity 2 = 36 := by decide
example : ¬ (slot 2 6 < capacity 2) := by decide
example : slot 2 17 < capacity 3 := by decide

-- With contrast enabled and no overriding bridge, the reference must be
-- among executed passes and strictly before the final pass.
def reference (start stop requested : Nat) := start + min requested (stop - start - 2)

theorem referenceInRange {a b r : Nat} (two : a + 2 ≤ b) :
    a ≤ reference a b r ∧ reference a b r < b - 1 := by
  unfold reference
  omega

example (r : Nat) : reference 1 3 r = 1 := by unfold reference; omega

end LoopSlots
