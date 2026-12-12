-- Independent examples for the imported predicates. Compile after Spec.lean.
import Spec

open Spec

-- Exhibit admissible inputs, all three verdicts, and the priority tie.
example : ∃ t u, t < 2^64 ∧ u < 2^64 ∧ Honest t u 0 :=
  ⟨0, 0, by decide, by decide, by unfold Honest; decide⟩
example : Honest 0 1 1 := by unfold Honest; decide
example : Honest 1 0 2 := by unfold Honest; decide
example : Honest 1 1 2 := by unfold Honest; decide
example : ¬ Honest 1 1 1 := by unfold Honest; decide
example : ¬ Honest 0 1 0 := by unfold Honest; decide
example : ¬ Honest 0 0 2 := by unfold Honest; decide

-- Calendar witnesses include a century exception and an invalid month.
example : GregorianLeap 2000 := by unfold GregorianLeap; decide
example : ¬ GregorianLeap 1900 := by unfold GregorianLeap; decide
example : GregorianDays 2000 2 29 := by
  constructor
  · exact fun _ => ⟨by decide, by decide, 28, rfl, fun _ => rfl,
      fun h => False.elim (h ⟨rfl, by unfold GregorianLeap; decide⟩)⟩
  · intro h; omega
example : ¬ GregorianDays 1900 2 29 := by
  intro h
  obtain ⟨_, _, b, hb, _, noLeap⟩ := h.1 (by decide)
  have eq : some 28 = some b := hb
  cases eq
  exact absurd (noLeap (fun l => (by unfold GregorianLeap; decide : ¬ GregorianLeap 1900) l.2)) (by decide)
example : GregorianDays 2026 13 30 := ⟨fun h => by omega, fun _ => rfl⟩
