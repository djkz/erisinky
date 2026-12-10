module
prelude
public import Expected
import Anneal.MirWp
import Init.Omega
import Init.ByCases
import Init.RCases
import Init.Data.Int.DivMod.Lemmas

set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1800
set_option maxHeartbeats 1000000
set_option maxRecDepth 1024

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.Framework.StepWp Spec

private theorem returns_of_exec {p : Program} {args : List Val} {fuel : Nat}
    {post : TerminalOut → Prop}
    (h : execProg p fuel { args := args } post) : Returns p args post := by
  let ⟨hs, ht, out, hb, hp⟩ :=
    wellFormed_and_spec_of_wp p { args := args } fuel post (wpProg_of_execProg h)
  exact ⟨hs, ht, out, hb, hp⟩

private theorem scalarBitsBound (w : IntWidth) {b : BitVec 128}
    (h : truncateBits w b = b) : b.toNat < intWidthModulus w := by
  have hh := congrArg BitVec.toNat h
  rw [toNat_truncateBits] at hh
  rw [← hh]
  exact Nat.mod_lt _ (intWidth_modulus_pos w)

private theorem bitsNat {w : IntWidth} {n : Nat} (hn : n < intWidthModulus w) :
    (BitVec.ofNat 128 n).toNat = n := by
  change n % (2^128) = n
  apply Nat.mod_eq_of_lt
  apply Nat.lt_of_lt_of_le hn
  cases w <;> decide

private theorem scalarArg {w : IntWidth} {n : Nat} (s : Bool)
    (hn : n < intWidthModulus w) :
    checkVal (.scalar ⟨w, s, BitVec.ofNat 128 n⟩) (.int w s) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt ((bitsNat hn).symm ▸ hn)⟩

private theorem twoArgs {args : List Val} {w₁ w₂ : IntWidth} {s₁ s₂ : Bool}
    (h : checkArgsMatch args [.int w₁ s₁, .int w₂ s₂] = true) :
    ∃ b₁ b₂ : BitVec 128,
      args = [.scalar ⟨w₁, s₁, b₁⟩, .scalar ⟨w₂, s₂, b₂⟩] ∧
      b₁.toNat < intWidthModulus w₁ ∧ b₂.toNat < intWidthModulus w₂ := by
  let ⟨a, tail, heq, ha, htail⟩ := checkArgsMatch_cons_iff.mp h
  let ⟨b, rest, htailEq, hb, hrest⟩ := checkArgsMatch_cons_iff.mp htail
  have hnil := checkArgsMatch_nil_iff.mp hrest
  subst args tail rest
  let ⟨ba, hea, hba⟩ := checkVal_int_iff.mp ha
  let ⟨bb, heb, hbb⟩ := checkVal_int_iff.mp hb
  subst a b
  exact ⟨ba, bb, rfl, scalarBitsBound w₁ hba, scalarBitsBound w₂ hbb⟩

private theorem cmpCountZero (n : Nat) (hn : n < 2^64) :
    evalBinOp .ne (unsigned .i64 n) (unsigned .i64 0) = .ok (.bool (n != 0)) := by
  change Except.ok (Val.bool (decodeScalar ⟨.i64, false, BitVec.ofNat 128 n⟩ != (0 : Int))) = _
  rw [decodeScalar_unsigned_of_lt (show (BitVec.ofNat 128 n).toNat < intWidthModulus .i64
    by rw [bitsNat (w := .i64) hn]; exact hn), bitsNat (w := .i64) hn]
  cases n <;> rfl

private theorem execTick {S Out : Type} {step : S → StepResult S Out}
    {done : S → Out → Prop} {fault : S → FaultKind → Prop} {fuel : Nat} {state : S} :
    execStepPred step done fault fuel state ↔
      if fuel = 0 then False else
        match step state with
        | .step next => execStepPred step done fault (fuel - 1) next
        | .done out => done state out
        | .fault kind => fault state kind := by
  cases fuel <;> rfl

private theorem verdictRun (t u : Nat) (ht : t < 2^64) (hu : u < 2^64)
    (bt bu : Bool) (hbt : (t != 0) = bt) (hbu : (u != 0) = bu) :
    execProg (entryProgForBody Captured.program 0) 24
      { args := [unsigned .i64 t, unsigned .i64 u] }
      (fun out => out = returned (unsigned .i8 (if bt then 2 else if bu then 1 else 0))) := by
  have hvt := scalarArg (w := .i64) false ht
  have hvu := scalarArg (w := .i64) false hu
  change checkVal (unsigned .i64 t) (.int .i64 false) = true at hvt
  change checkVal (unsigned .i64 u) (.int .i64 false) = true at hvu
  have valid : ValidEntryArgs Captured.body_0 [unsigned .i64 t, unsigned .i64 u] := by
    change (checkVal (unsigned .i64 t) (.int .i64 false) &&
      (checkVal (unsigned .i64 u) (.int .i64 false) && true)) = true
    rw [hvt, hvu]
    rfl
  have init := initState_entryProgForBody (p := Captured.program) (defId := 0)
    (body := Captured.body_0) rfl rfl valid
  have hct := (cmpCountZero t ht).trans (congrArg (fun b => Except.ok (Val.bool b)) hbt)
  have hcu := (cmpCountZero u hu).trans (congrArg (fun b => Except.ok (Val.bool b)) hbu)
  have c0 : evalConstLit (.int .i64 false) (.scalar (BitVec.ofNat 128 0)) =
      .ok (unsigned .i64 0) := rfl
  have cb (b : Bool) : checkVal (.bool b) .bool = true := by cases b <;> rfl
  have b0 : evalConstLit .bool (.scalar (BitVec.ofNat 128 0)) = .ok (.bool false) := rfl
  have k0 : evalConstLit (.int .i8 false) (.scalar (BitVec.ofNat 128 0)) = .ok (unsigned .i8 0) := rfl
  have k1 : evalConstLit (.int .i8 false) (.scalar (BitVec.ofNat 128 1)) = .ok (unsigned .i8 1) := rfl
  have k2 : evalConstLit (.int .i8 false) (.scalar (BitVec.ofNat 128 2)) = .ok (unsigned .i8 2) := rfl
  have v0 : checkVal (unsigned .i8 0) (.int .i8 false) = true := rfl
  have v1 : checkVal (unsigned .i8 1) (.int .i8 false) = true := rfl
  have v2 : checkVal (unsigned .i8 2) (.int .i8 false) = true := rfl
  unfold execProg
  rw [init]
  change execState _ 24
    { frames := [{ defId := 0, blockIdx := 0, stmtIdx := 0, locals :=
        [.immediate none, .immediate (some (unsigned .i64 t)),
          .immediate (some (unsigned .i64 u)), .dead, .dead, .dead, .dead] }],
      callerMem := ⟨[]⟩, mem := entryMemory } _
  unfold execState execOutcomeState execStepOutcome
  cases bt <;> cases bu
  all_goals
    repeat
      first
      | (rw [execTick]
         simp (config := { decide := true, failIfUnchanged := false }) only [
           evalStep, activeFrameBody, entryProgForBody, Captured.program,
           Captured.body_0, Trusted.MirSemantics.getElem?, Trusted.MirSemantics.setElem?,
           attachCallers, evalStatement, deallocateLocal, liveUninitSlot, evalTerminator, evalRvalue,
           evalPrimitiveOperand, evalOperandToSlot, writePlace, jumpToBlock, evalBoolSwitchBranches,
           Nat.reduceAdd, Nat.reduceSub, Nat.reduceBEq, ite_true, ite_false,
           Bool.true_and, Bool.false_and, Bool.not_true, Bool.not_false, c0, cb, b0, k0, k1, k2, v0, v1, v2, hvt, hvu, hct, hcu])
      | rfl
  all_goals rfl

private theorem returns_of_exact {p : Program} {args : List Val} {fuel : Nat}
    {out : TerminalOut} {post : TerminalOut → Prop}
    (run : execProg p fuel { args := args } (fun got => got = out))
    (claim : post out) : Returns p args post := by
  let ⟨_, behavior, terminates, postHolds⟩ := spec_and_behavior_of_wp_eq (wpProg_of_execProg run)
  exact ⟨postHolds _ claim, terminates, out, behavior, claim⟩

private theorem verdictModel (t u : Nat) :
    Honest t u (if t != 0 then 2 else if u != 0 then 1 else 0) := by
  cases t <;> cases u <;> simp [Honest]

private theorem honesty : Honesty (entryProgForBody Captured.program 0) := by
  intro t u ht hu
  exact returns_of_exact (verdictRun t u ht hu (t != 0) (u != 0) rfl rfl)
    ⟨_, rfl, verdictModel t u⟩

private theorem bitsRoundtrip (b : BitVec 128) : BitVec.ofNat 128 b.toNat = b := by
  apply bitVec_eq_of_toNat_eq
  exact Nat.mod_eq_of_lt b.isLt

private theorem verdictSafe (args : List Val) (valid : ValidEntryArgs Captured.body_0 args) :
    WellFormed (entryProgForBody Captured.program 0) { args := args } := by
  let ⟨t, u, ha, ht, hu⟩ := twoArgs valid
  have htBits := bitsRoundtrip t
  have huBits := bitsRoundtrip u
  have hx : args = [unsigned .i64 t.toNat, unsigned .i64 u.toNat] := by
    rw [ha]
    unfold unsigned
    rw [htBits, huBits]
  rw [hx]
  exact (honesty _ _ ht hu).1.1

private def signed32 (b : Nat) : Val := .scalar ⟨.i32, true, BitVec.ofNat 128 b⟩

private noncomputable def remainderScalar (x : Int) : ScalarVal :=
  ⟨.i32, true, truncateBits .i32 (bvOfInt 128 x)⟩

private theorem remWf (x : Int) :
    checkVal (.scalar (remainderScalar x)) (.int .i32 true) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_idem _ _⟩

private theorem decodedYear (b : BitVec 32) :
    decodeScalar ⟨.i32, true, BitVec.ofNat 128 b.toNat⟩ = bvToInt b := by
  have hn : b.toNat < intWidthModulus .i32 := b.isLt
  have hbits := bitsNat hn
  unfold bvToInt
  by_cases h : b.toNat < 2147483648
  · rw [decodeScalar_signed_of_lt_half (by rw [hbits]; exact h)]
    have hd : 2 * b.toNat < 2^32 := by omega
    rw [ite_prop_true hd, hbits]
  · have hge : 2147483648 ≤ b.toNat := by omega
    rw [decodeScalar_signed_of_ge_half (by rw [hbits]; exact hge)
      (by rw [hbits]; exact hn), hbits]
    have hd : ¬ 2 * b.toNat < 2^32 := by omega
    rw [ite_prop_false hd]
    change Int.negSucc (4294967296 - b.toNat - 1) =
      Int.ofNat b.toNat - Int.ofNat 4294967296
    have hlo : b.toNat < 4294967296 := hn
    change Int.negSucc (4294967296 - b.toNat - 1) = Int.subNatNat b.toNat 4294967296
    rw [Int.subNatNat_of_lt hlo]
    rfl

private theorem remDecode (x : Int) (lo : -2147483648 ≤ x) (hi : x < 2147483648) :
    decodeScalar (remainderScalar x) = x := by
  cases x with
  | ofNat n =>
    have hn : n < 2147483648 := Int.ofNat_lt.mp (show Int.ofNat n < Int.ofNat 2147483648 from hi)
    have hmod : n < intWidthModulus .i32 := Nat.lt_trans hn (by decide)
    have hbits : (truncateBits .i32 (bvOfInt 128 (Int.ofNat n))).toNat = n := by
      change (truncateBits .i32 (bvOfInt 128 (Int.ofNat n))).toNat = n
      rw [truncateBits_bvOfInt_ofNat_toNat, (show Nat.mod n (intWidthModulus .i32) = n from Nat.mod_eq_of_lt hmod)]
    exact (decodeScalar_signed_of_lt_half (w := .i32) (by rw [hbits]; exact hn)).trans
      (congrArg Int.ofNat hbits)
  | negSucc n =>
    have hn : n < 2147483648 := by omega
    have hmod : n < intWidthModulus .i32 := Nat.lt_trans hn (by decide)
    have hbits : (truncateBits .i32 (bvOfInt 128 (Int.negSucc n))).toNat = 4294967296 - (n + 1) := by
      change (truncateBits .i32 (bvOfInt 128 (Int.negSucc n))).toNat = _
      rw [truncateBits_bvOfInt_negSucc_toNat, (show Nat.mod n (intWidthModulus .i32) = n from Nat.mod_eq_of_lt hmod)]
      rfl
    have hge : intWidthHalfModulus .i32 ≤ (truncateBits .i32 (bvOfInt 128 (Int.negSucc n))).toNat := by
      rw [hbits]
      change 2147483648 ≤ 4294967296 - (n + 1)
      omega
    have hlt : (truncateBits .i32 (bvOfInt 128 (Int.negSucc n))).toNat < intWidthModulus .i32 := by
      rw [hbits]
      change 4294967296 - (n + 1) < 4294967296
      omega
    change decodeScalar ⟨.i32, true, truncateBits .i32 (bvOfInt 128 (Int.negSucc n))⟩ = _
    rw [decodeScalar_signed_of_ge_half hge hlt, hbits]
    change Int.negSucc (4294967296 - (4294967296 - (n + 1)) - 1) = Int.negSucc n
    exact congrArg Int.negSucc (by omega)

private theorem emodEq (x y : Int) : intEmod x y = x % y := by cases x <;> rfl

private theorem tmodEq (x y : Int) : intTmod x y = x.tmod y := by
  cases x <;> cases y <;> rfl

private theorem truncZeroIff (x d : Int) :
    intTmod x d = 0 ↔ intEmod x d = 0 := by
  rw [tmodEq, emodEq, ← Int.dvd_iff_tmod_eq_zero, Int.dvd_iff_emod_eq_zero]

private theorem evalRemInt (x : Int) (n : Nat) (hn : 0 < n) :
    evalArithOp .rem .i32 true x (Int.ofNat n) =
      .ok (.scalar (remainderScalar (intTmod x (Int.ofNat n)))) := by
  have hzero : ((Int.ofNat n) == 0) = false := by
    cases n with
    | zero => exact False.elim ((Nat.lt_irrefl 0) hn)
    | succ k => rfl
  have hneg : ((Int.ofNat n) == (-1 : Int)) = false := rfl
  have f : ¬ ((false : Bool) = true) := by decide
  have unchecked : BinOp.isUnchecked .rem = false := rfl
  have overflowing : BinOp.isOverflowing .rem = false := rfl
  delta evalArithOp
  dsimp only
  simp only [hzero, hneg, Bool.true_and, Bool.and_false, Bool.false_or,
    Bool.false_and, unchecked, overflowing, ite_prop_false f, truncateScalar_signed_eq] <;> rfl

private theorem evalBinOpRem32 (lb rb : BitVec 128) :
    evalBinOp .rem (.scalar ⟨.i32, true, lb⟩) (.scalar ⟨.i32, true, rb⟩) =
      evalArithOp .rem .i32 true (decodeScalar ⟨.i32, true, lb⟩)
        (decodeScalar ⟨.i32, true, rb⟩) := by
  delta evalBinOp
  dsimp only
  have b : IntWidth.beq .i32 .i32 = true := rfl
  have s : BinOp.isShift .rem = false := rfl
  have f : ¬ ((false : Bool) = true) := by decide
  have tt : ((true : Bool) == true) = true := rfl
  simp only [b, s, tt, Bool.true_and, Bool.not_true, ite_prop_false f]
  
private theorem evalRem (bits : BitVec 32) (n : Nat) (hn : 0 < n)
    (hn' : n ≤ 400) :
    evalBinOp .rem (yearArg bits) (signed32 n) =
      .ok (.scalar (remainderScalar (intTmod (bvToInt bits) (Int.ofNat n)))) := by
  have hsmall : n < intWidthHalfModulus .i32 :=
    Nat.lt_of_le_of_lt hn' (by decide)
  have hnMod : n < intWidthModulus .i32 := Nat.lt_trans hsmall (by decide)
  have hnBits := bitsNat hnMod
  have hrhs : decodeScalar ⟨.i32, true, BitVec.ofNat 128 n⟩ = Int.ofNat n :=
    (decodeScalar_signed_of_lt_half (w := .i32) (b := BitVec.ofNat 128 n)
      (hnBits.symm ▸ hsmall)).trans (congrArg Int.ofNat hnBits)
  change evalBinOp .rem
    (.scalar ⟨.i32, true, BitVec.ofNat 128 bits.toNat⟩)
    (.scalar ⟨.i32, true, BitVec.ofNat 128 n⟩) = _
  rewrite [evalBinOpRem32, decodedYear, hrhs]
  exact evalRemInt _ n hn

private theorem remTest (bits : BitVec 32) (n : Nat) (hn : 0 < n)
    (hn' : n ≤ 400) :
    evalBinOp .eq
      (.scalar (remainderScalar (intTmod (bvToInt bits) (Int.ofNat n)))) (signed32 0) =
      .ok (.bool (decide (intEmod (bvToInt bits) (Int.ofNat n) = 0))) := by
  let x := bvToInt bits
  have habs : (intTmod x (Int.ofNat n)).natAbs < n := by
    rw [tmodEq, Int.natAbs_tmod]
    exact Nat.mod_lt _ hn
  have hdecode := remDecode (intTmod x (Int.ofNat n))
    (by omega) (by omega)
  change Except.ok (Val.bool (decodeScalar (remainderScalar (intTmod x (Int.ofNat n))) == 0)) = _
  rw [hdecode]
  change Except.ok (Val.bool (decide (intTmod x (Int.ofNat n) = 0))) = _
  rw [decide_eq_decide.mpr (truncZeroIff x (Int.ofNat n))]


private theorem yearWf (bits : BitVec 32) : checkVal (yearArg bits) (.int .i32 true) = true :=
  scalarArg true bits.isLt

private def leapModel (b4 b100 b400 : Bool) : Bool := (b4 && !b100) || b400

private theorem constBool0 :
    evalConstLit .bool (.scalar (BitVec.ofNat 128 0)) = .ok (.bool false) := rfl

private theorem constBool1 :
    evalConstLit .bool (.scalar (BitVec.ofNat 128 1)) = .ok (.bool true) := rfl

private theorem validBool (b : Bool) : checkVal (.bool b) .bool = true := by cases b <;> rfl

private theorem andFalse (b : Bool) : evalBinOp .bitAnd (.bool false) (.bool b) = .ok (.bool false) := rfl

private theorem evalBinOpEq32 (lb rb : BitVec 128) :
    evalBinOp .eq (.scalar ⟨.i32, true, lb⟩) (.scalar ⟨.i32, true, rb⟩) =
      .ok (.bool (decodeScalar ⟨.i32, true, lb⟩ == decodeScalar ⟨.i32, true, rb⟩)) := by
  delta evalBinOp
  dsimp only
  have b : IntWidth.beq .i32 .i32 = true := rfl
  have s : BinOp.isShift .eq = false := rfl
  have f : ¬ ((false : Bool) = true) := by decide
  have tt : ((true : Bool) == true) = true := rfl
  simp only [b, s, tt, Bool.true_and, Bool.not_true, ite_prop_false f]

private theorem testYearMin (bits : BitVec 32) :
    evalBinOp .eq (yearArg bits) (signed32 2147483648) =
      .ok (.bool (decodeScalar ⟨.i32, true, BitVec.ofNat 128 bits.toNat⟩ ==
        decodeScalar ⟨.i32, true, BitVec.ofNat 128 2147483648⟩)) :=
  evalBinOpEq32 _ _

private theorem notMinusOne (n : Nat) (hn : n < 2147483648) :
    evalBinOp .eq (signed32 n) (signed32 4294967295) = .ok (.bool false) := by
  have hmod : n < intWidthModulus .i32 := Nat.lt_trans hn (by decide)
  have hbits := bitsNat hmod
  have hL : decodeScalar ⟨.i32, true, BitVec.ofNat 128 n⟩ = Int.ofNat n :=
    (decodeScalar_signed_of_lt_half (w := .i32) (hbits.symm ▸ hn)).trans (congrArg Int.ofNat hbits)
  have hR : decodeScalar ⟨.i32, true, BitVec.ofNat 128 4294967295⟩ = Int.negSucc 0 :=
    decodeScalar_signed_of_ge_half (w := .i32) (by decide) (by decide)
  change evalBinOp .eq (.scalar ⟨.i32, true, BitVec.ofNat 128 n⟩)
    (.scalar ⟨.i32, true, BitVec.ofNat 128 4294967295⟩) = _
  rw [evalBinOpEq32, hL, hR]
  rfl

private theorem remTestNe (bits : BitVec 32) (n : Nat) (hn : 0 < n) (hn' : n ≤ 400) :
    evalBinOp .ne
      (.scalar (remainderScalar (intTmod (bvToInt bits) (Int.ofNat n)))) (signed32 0) =
      .ok (.bool (!(decide (intEmod (bvToInt bits) (Int.ofNat n) = 0)))) := by
  have h := remTest bits n hn hn'
  change Except.ok (Val.bool (decodeScalar (remainderScalar (intTmod (bvToInt bits)
    (Int.ofNat n))) == 0)) = _ at h
  change Except.ok (Val.bool (!(decodeScalar (remainderScalar (intTmod (bvToInt bits)
    (Int.ofNat n))) == 0))) = _
  exact congrArg (fun b => Except.ok (Val.bool (!b))) (Val.bool.inj (Except.ok.inj h))

private theorem leapEntry (bits : BitVec 32) :
    ValidEntryArgs Captured.body_1 [yearArg bits] := by
  change (checkVal (yearArg bits) (.int .i32 true) && true) = true
  rw [yearWf]
  rfl

private def months : List (BitVec 128 × BasicBlockId) :=
  [(BitVec.ofNat 128 1, 4), (BitVec.ofNat 128 3, 4), (BitVec.ofNat 128 5, 4),
   (BitVec.ofNat 128 7, 4), (BitVec.ofNat 128 8, 4), (BitVec.ofNat 128 10, 4),
   (BitVec.ofNat 128 12, 4), (BitVec.ofNat 128 4, 3), (BitVec.ofNat 128 6, 3),
   (BitVec.ofNat 128 9, 3), (BitVec.ofNat 128 11, 3), (BitVec.ofNat 128 2, 2)]

private theorem monthBits (m : Nat) (hm : m < 2^32) :
    truncateBits .i32 (BitVec.ofNat 128 m) = BitVec.ofNat 128 m :=
  truncateBits_of_toNat_lt ((bitsNat (w := .i32) hm).symm ▸ hm)

private theorem invalidMonthDispatch (m : Nat) (hm : m < 2^32) (h : 12 < m) :
    evalSwitchBranches .i32 (BitVec.ofNat 128 m) 1 months = .ok 1 := by
  have unequal (n : Nat) (hn₁ : 0 < n) (hn : n ≤ 12) :
      ((BitVec.ofNat 128 m) == (BitVec.ofNat 128 n)) = false := by
    apply beq_eq_false_iff_ne.mpr
    intro eq
    have hn' : n < 2^32 := Nat.lt_of_le_of_lt hn (by decide)
    have hnat := congrArg BitVec.toNat eq
    rw [bitsNat (w := .i32) hm, bitsNat (w := .i32) hn'] at hnat
    omega
  have k1 := unequal 1 (by decide) (by decide)
  have k2 := unequal 2 (by decide) (by decide)
  have k3 := unequal 3 (by decide) (by decide)
  have k4 := unequal 4 (by decide) (by decide)
  have k5 := unequal 5 (by decide) (by decide)
  have k6 := unequal 6 (by decide) (by decide)
  have k7 := unequal 7 (by decide) (by decide)
  have k8 := unequal 8 (by decide) (by decide)
  have k9 := unequal 9 (by decide) (by decide)
  have k10 := unequal 10 (by decide) (by decide)
  have k11 := unequal 11 (by decide) (by decide)
  have k12 := unequal 12 (by decide) (by decide)
  have canon (n : Nat) (hn : n ≤ 12) := monthBits n (Nat.lt_of_le_of_lt hn (by decide))
  simp (config := { decide := true }) only [months, evalSwitchBranches, monthBits m hm,
    canon 1 (by decide), canon 2 (by decide), canon 3 (by decide), canon 4 (by decide),
    canon 5 (by decide), canon 6 (by decide), canon 7 (by decide), canon 8 (by decide),
    canon 9 (by decide), canon 10 (by decide), canon 11 (by decide), canon 12 (by decide),
    k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, ite_false, bne_self_eq_false]

private theorem calendarEntry (bits : BitVec 32) (m : Nat) (hm : m < 2^32) :
    ValidEntryArgs Captured.body_2 [yearArg bits, unsigned .i32 m] := by
  have h := scalarArg (w := .i32) false hm
  change checkVal (unsigned .i32 m) (.int .i32 false) = true at h
  change (checkVal (yearArg bits) (.int .i32 true) &&
    (checkVal (unsigned .i32 m) (.int .i32 false) && true)) = true
  rw [yearWf, h]
  rfl

private def monthFrame (bits : BitVec 32) (m : Nat) : FrameState :=
  { defId := 2, blockIdx := 0, stmtIdx := 0,
    locals := [.immediate none, .immediate (some (yearArg bits)),
      .immediate (some (unsigned .i32 m)), .dead, .dead] }

private theorem calendarDispatch (bits : BitVec 32) (m target : Nat)
    (h : evalSwitchBranches .i32 (BitVec.ofNat 128 m) 1 months = .ok target) :
    evalStep (entryProgForBody Captured.program 2) 0
      ⟨[{ monthFrame bits m with stmtIdx := 1 }], ⟨[]⟩, entryMemory⟩ =
        .step ⟨[{ monthFrame bits m with blockIdx := target }], ⟨[]⟩, entryMemory⟩ := by
  unfold months at h
  simp (config := { decide := true }) only [
    evalStep, activeFrameBody, monthFrame, entryProgForBody, Captured.program, Captured.body_2,
    Trusted.MirSemantics.getElem?, Nat.reduceBEq, attachCallers, evalTerminator,
    evalPrimitiveOperand, evalOperandToSlot, jumpToBlock, unsigned, h, ite_true, ite_false]

private theorem calendarRunStart (bits : BitVec 32) (m target fuel : Nat)
    (hm : m < 2^32)
    (route : evalSwitchBranches .i32 (BitVec.ofNat 128 m) 1 months = .ok target)
    (post : TerminalOut → Prop)
    (rest : execOutcomeState (entryProgForBody Captured.program 2) post (fun _ => False) fuel
      ⟨[{ monthFrame bits m with blockIdx := target }], ⟨[]⟩, entryMemory⟩) :
    execProg (entryProgForBody Captured.program 2) (fuel + 2)
      { args := [yearArg bits, unsigned .i32 m] } post := by
  have init := initState_entryProgForBody (p := Captured.program) (defId := 2)
    (body := Captured.body_2) rfl rfl (calendarEntry bits m hm)
  have frame : retagDefId 2 (mkState 0 0 (initLocalsLoop Captured.body_2
      [yearArg bits, unsigned .i32 m] 0 Captured.body_2.locals)) =
      State.mk [monthFrame bits m] ⟨[]⟩ entryMemory := rfl
  unfold execProg
  rewrite [init, frame]
  have firstStep : evalStep (entryProgForBody Captured.program 2) 0
      ⟨[monthFrame bits m], ⟨[]⟩, entryMemory⟩ =
        .step ⟨[{ monthFrame bits m with stmtIdx := 1 }], ⟨[]⟩, entryMemory⟩ := rfl
  change execState (entryProgForBody Captured.program 2) (fuel + 2)
    ⟨[monthFrame bits m], ⟨[]⟩, entryMemory⟩ post
  unfold execState execOutcomeState execStepOutcome
  rewrite [execStepPred_succ_iff (fuel := fuel + 1), firstStep]
  dsimp only
  rewrite [execStepPred_succ_iff (fuel := fuel), calendarDispatch bits m target route]
  exact rest

private theorem ordinaryRun (bits : BitVec 32) (m target days : Nat)
    (hm : m < 2^32)
    (route : evalSwitchBranches .i32 (BitVec.ofNat 128 m) 1 months = .ok target)
    (pair : (target = 1 ∧ days = 30) ∨ (target = 3 ∧ days = 30) ∨
      (target = 4 ∧ days = 31)) :
    execProg (entryProgForBody Captured.program 2) 5
      { args := [yearArg bits, unsigned .i32 m] }
      (fun out => out = returned (unsigned .i32 days)) := by
  apply calendarRunStart bits m target 3 hm route
  rcases pair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl


private def leapInitial (bits : BitVec 32) : List LocalSlot :=
  [.immediate none, .immediate (some (yearArg bits)), .dead, .dead, .dead,
    .immediate none, .immediate none, .immediate none, .immediate none, .dead,
    .dead, .dead, .immediate none, .immediate none, .immediate none,
    .immediate none, .dead, .dead, .immediate none, .immediate none,
    .immediate none, .immediate none]

private theorem leapInitialEq (bits : BitVec 32) :
    initLocalsLoop Captured.body_1 [yearArg bits] 0 Captured.body_1.locals = leapInitial bits := rfl

private def leapFrame (bits : BitVec 32) : FrameState :=
  { defId := 1, blockIdx := 0, stmtIdx := 0, locals := leapInitial bits }

private theorem leapPaths (bits : BitVec 32) (b4 b100 b400 : Bool)
    (h4 : decide (intEmod (bvToInt bits) 4 = 0) = b4)
    (h100 : decide (intEmod (bvToInt bits) 100 = 0) = b100)
    (h400 : decide (intEmod (bvToInt bits) 400 = 0) = b400) :
    execOutcomeState (entryProgForBody Captured.program 1)
      (fun out => out = returned (.bool (leapModel b4 b100 b400))) (fun _ => False) 50
      ⟨[leapFrame bits], ⟨[]⟩, entryMemory⟩ ∧
    execOutcomeState (entryProgForBody Captured.program 2)
      (fun out => out = returned (unsigned .i32 (if leapModel b4 b100 b400 then 29 else 28)))
      (fun _ => False) 64
      ⟨[{ monthFrame bits 2 with blockIdx := 2 }], ⟨[]⟩, entryMemory⟩ := by
  have r4 := evalRem bits 4 (by decide) (by decide)
  have r100 := evalRem bits 100 (by decide) (by decide)
  have r400 := evalRem bits 400 (by decide) (by decide)
  have e4 := remTest bits 4 (by decide) (by decide)
  have ne100 := remTestNe bits 100 (by decide) (by decide)
  have e400 := remTest bits 400 (by decide) (by decide)
  change _ = Except.ok (Val.bool (decide (intEmod (bvToInt bits) 4 = 0))) at e4
  change _ = Except.ok (Val.bool (!(decide (intEmod (bvToInt bits) 100 = 0)))) at ne100
  change _ = Except.ok (Val.bool (decide (intEmod (bvToInt bits) 400 = 0))) at e400
  rw [h4] at e4
  rw [h100] at ne100
  rw [h400] at e400
  have c0 : evalConstLit (.int .i32 true) (.scalar (BitVec.ofNat 128 0)) = .ok (signed32 0) := rfl
  have c4 : evalConstLit (.int .i32 true) (.scalar (BitVec.ofNat 128 4)) = .ok (signed32 4) := rfl
  have c100 : evalConstLit (.int .i32 true) (.scalar (BitVec.ofNat 128 100)) = .ok (signed32 100) := rfl
  have c400 : evalConstLit (.int .i32 true) (.scalar (BitVec.ofNat 128 400)) = .ok (signed32 400) := rfl
  have cmin : evalConstLit (.int .i32 true) (.scalar (BitVec.ofNat 128 2147483648)) = .ok (signed32 2147483648) := rfl
  have cneg : evalConstLit (.int .i32 true) (.scalar (BitVec.ofNat 128 4294967295)) = .ok (signed32 4294967295) := rfl
  have z4 : evalBinOp .eq (signed32 4) (signed32 0) = .ok (.bool false) := rfl
  have z100 : evalBinOp .eq (signed32 100) (signed32 0) = .ok (.bool false) := rfl
  have z400 : evalBinOp .eq (signed32 400) (signed32 0) = .ok (.bool false) := rfl
  have n4 := notMinusOne 4 (by decide)
  have n100 := notMinusOne 100 (by decide)
  have n400 := notMinusOne 400 (by decide)
  have c28 : evalConstLit (.int .i32 false) (.scalar (BitVec.ofNat 128 28)) =
    .ok (unsigned .i32 28) := rfl
  have c29 : evalConstLit (.int .i32 false) (.scalar (BitVec.ofNat 128 29)) =
    .ok (unsigned .i32 29) := rfl
  have v28 : checkVal (unsigned .i32 28) (.int .i32 false) = true := rfl
  have v29 : checkVal (unsigned .i32 29) (.int .i32 false) = true := rfl
  have lea := leapInitialEq bits
  simp only [Captured.body_1, List.append] at lea
  constructor
  all_goals unfold execOutcomeState execStepOutcome
  all_goals cases b4 <;> cases b100 <;> cases b400
  all_goals
    repeat
      first
      | (rw [execTick]
         simp (config := {decide := true, failIfUnchanged := false}) only [
           evalStep, activeFrameBody, entryProgForBody, Captured.program, Captured.body_1, Captured.body_2,
           Trusted.MirSemantics.getElem?, Trusted.MirSemantics.setElem?,
           attachCallers, evalStatement, deallocateLocal, liveUninitSlot, evalTerminator, evalRvalue,
           evalPrimitiveOperand, evalOperandToSlot, writePlace, jumpToBlock, evalBoolSwitchBranches,
           Nat.reduceAdd, Nat.reduceSub, Nat.reduceBEq, ite_true, ite_false,
           Bool.true_and, Bool.false_and, Bool.true_or, Bool.false_or, Bool.not_true, Bool.not_false, leapModel,
           constBool0, constBool1, validBool, c0, c4, c100, c400, cmin, cneg, z4, z100, z400,
           n4, n100, n400, testYearMin, andFalse, yearWf, remWf, r4, r100, r400,
           e4, ne100, e400, c28, c29, v28, v29, leapFrame, monthFrame, leapInitial,
           evalCallTerminator, evalCallArgs, evalCallArg, evalNonRootReturn, localsHaveIndirect,
           lea, List.drop, List.take, List.any, List.append, List.cons_append, List.nil_append])
      | rfl



private noncomputable def leapBool (y : Int) : Bool :=
  leapModel (decide (intEmod y 4 = 0)) (decide (intEmod y 100 = 0))
    (decide (intEmod y 400 = 0))

private theorem leapBoolIff (y : Int) :
    leapBool y = true ↔ GregorianLeap y := by
  by_cases h4 : intEmod y 4 = 0 <;> by_cases h100 : intEmod y 100 = 0 <;>
    by_cases h400 : intEmod y 400 = 0 <;>
    simp [leapBool, leapModel, GregorianLeap, h4, h100, h400]

private theorem leapCorrect : LeapCorrect (entryProgForBody Captured.program 1) := by
  intro bits
  have run := (leapPaths bits _ _ _ rfl rfl rfl).1
  have init := initState_entryProgForBody (p := Captured.program) (defId := 1)
    (body := Captured.body_1) rfl rfl (leapEntry bits)
  have execution : execProg (entryProgForBody Captured.program 1) 50 { args := [yearArg bits] }
      (fun out => out = returned (.bool (leapBool (bvToInt bits)))) := by
    unfold execProg
    rewrite [init, leapInitialEq]
    exact run
  exact returns_of_exact execution ⟨_, rfl, leapBoolIff _⟩

private theorem invalidDays (y : Int) {m : Nat} (h : m = 0 ∨ 12 < m) :
    GregorianDays y m 30 := by
  refine ⟨fun hm => False.elim (by omega), fun _ => rfl⟩

private theorem ordinaryDays (y : Int) {m d : Nat} (lo : 1 ≤ m) (hi : m ≤ 12)
    (notFeb : m ≠ 2) (bounds : 28 ≤ d ∧ d ≤ 31)
    (row : commonYear[m - 1]? = some d) : GregorianDays y m d := by
  refine ⟨fun _ => ⟨bounds.1, bounds.2, d, row, ?_, fun _ => rfl⟩,
    fun hm => False.elim (by omega)⟩
  intro h
  exact False.elim (notFeb h.1)

private theorem febDays (y : Int) :
    GregorianDays y 2 (if leapBool y then 29 else 28) := by
  refine ⟨?_, fun h => False.elim (by omega)⟩
  intro hm
  by_cases hy : GregorianLeap y
  · have h := (leapBoolIff y).mpr hy
    rw [h]
    exact ⟨by decide, by decide, 28, rfl, fun _ => rfl, fun hn =>
      False.elim (hn ⟨rfl, hy⟩)⟩
  · have h : leapBool y = false := by
      cases hb : leapBool y
      · rfl
      · exact False.elim (hy ((leapBoolIff y).mp hb))
    rw [h]
    exact ⟨by decide, by decide, 28, rfl, fun hg =>
      False.elim (hy hg.2), fun _ => rfl⟩

private theorem febRun (bits : BitVec 32) : Returns (entryProgForBody Captured.program 2)
    [yearArg bits, unsigned .i32 2]
    (fun out => ∃ d, out = returned (unsigned .i32 d) ∧ GregorianDays (bvToInt bits) 2 d) := by
  have run := (leapPaths bits _ _ _ rfl rfl rfl).2
  have execution := calendarRunStart bits 2 2 64 (by decide) rfl _ run
  exact returns_of_exact execution ⟨_, rfl, febDays _⟩

private theorem calendarCorrect : Calendar (entryProgForBody Captured.program 2) := by
  intro bits m hm
  have casesMonth : m = 0 ∨ m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 ∨ m = 6 ∨
      m = 7 ∨ m = 8 ∨ m = 9 ∨ m = 10 ∨ m = 11 ∨ m = 12 ∨ 12 < m := by omega
  rcases casesMonth with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | high
  · exact returns_of_exact (ordinaryRun bits 0 1 30 hm rfl (.inl ⟨rfl, rfl⟩))
      ⟨30, rfl, invalidDays _ (.inl rfl)⟩
  · exact returns_of_exact (ordinaryRun bits 1 4 31 hm rfl (.inr (.inr ⟨rfl, rfl⟩)))
      ⟨31, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact febRun bits
  · exact returns_of_exact (ordinaryRun bits 3 4 31 hm rfl (.inr (.inr ⟨rfl, rfl⟩)))
      ⟨31, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits 4 3 30 hm rfl (.inr (.inl ⟨rfl, rfl⟩)))
      ⟨30, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits 5 4 31 hm rfl (.inr (.inr ⟨rfl, rfl⟩)))
      ⟨31, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits 6 3 30 hm rfl (.inr (.inl ⟨rfl, rfl⟩)))
      ⟨30, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits 7 4 31 hm rfl (.inr (.inr ⟨rfl, rfl⟩)))
      ⟨31, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits 8 4 31 hm rfl (.inr (.inr ⟨rfl, rfl⟩)))
      ⟨31, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits 9 3 30 hm rfl (.inr (.inl ⟨rfl, rfl⟩)))
      ⟨30, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits 10 4 31 hm rfl (.inr (.inr ⟨rfl, rfl⟩)))
      ⟨31, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits 11 3 30 hm rfl (.inr (.inl ⟨rfl, rfl⟩)))
      ⟨30, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits 12 4 31 hm rfl (.inr (.inr ⟨rfl, rfl⟩)))
      ⟨31, rfl, ordinaryDays _ (by decide) (by decide) (by decide) (by decide) rfl⟩
  · exact returns_of_exact (ordinaryRun bits m 1 30 hm (invalidMonthDispatch m hm high) (.inl ⟨rfl, rfl⟩))
      ⟨30, rfl, invalidDays _ (.inr high)⟩

private theorem yearRoundtrip (b : BitVec 128) (h : b.toNat < 2^32) :
    yearArg (BitVec.ofNat 32 b.toNat) = .scalar ⟨.i32, true, b⟩ := by
  unfold yearArg
  have eq : (BitVec.ofNat 32 b.toNat).toNat = b.toNat := Nat.mod_eq_of_lt h
  rw [eq, bitsRoundtrip]

private theorem leapSafe (args : List Val) (valid : ValidEntryArgs Captured.body_1 args) :
    WellFormed (entryProgForBody Captured.program 1) { args := args } := by
  have v : checkArgsMatch args [.int .i32 true] = true := valid
  let ⟨arg, rest, ha, hv, hr⟩ := checkArgsMatch_cons_iff.mp v
  have hn := checkArgsMatch_nil_iff.mp hr
  let ⟨b, hb, ht⟩ := checkVal_int_iff.mp hv
  subst args rest arg
  rw [← yearRoundtrip b (scalarBitsBound .i32 ht)]
  exact (leapCorrect _).1.1

private theorem calendarSafe (args : List Val) (valid : ValidEntryArgs Captured.body_2 args) :
    WellFormed (entryProgForBody Captured.program 2) { args := args } := by
  let ⟨y, m, ha, hy, hm⟩ := twoArgs valid
  have hx : args = [yearArg (BitVec.ofNat 32 y.toNat), unsigned .i32 m.toNat] := by
    rw [ha, yearRoundtrip y hy]
    unfold unsigned
    rw [bitsRoundtrip m]
  rw [hx]
  exact (calendarCorrect _ _ hm).1.1

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ⟨0, rfl, honesty⟩, ⟨1, rfl, leapCorrect⟩,
    ⟨2, rfl, calendarCorrect⟩⟩
  intro id body found
  rcases id with _ | ⟨_ | ⟨_ | id⟩⟩
  · have eq : Captured.body_0 = body := Option.some.inj found
    subst body
    exact ⟨found, rfl, fun args valid _ => verdictSafe args valid⟩
  · have eq : Captured.body_1 = body := Option.some.inj found
    subst body
    exact ⟨found, rfl, fun args valid _ => leapSafe args valid⟩
  · have eq : Captured.body_2 = body := Option.some.inj found
    subst body
    exact ⟨found, rfl, fun args valid _ => calendarSafe args valid⟩
  · cases found

end Proof
