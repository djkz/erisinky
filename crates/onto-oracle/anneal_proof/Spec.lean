-- Copyright 2026 The Fuchsia Authors
--
-- Licensed under a BSD-style license <LICENSE-BSD>, Apache License, Version 2.0
-- <LICENSE-APACHE or https://www.apache.org/licenses/LICENSE-2.0>, or the MIT
-- license <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your option.
-- This file may not be copied, modified, or distributed except according to
-- those terms.

module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def unsigned (width : IntWidth) (n : Nat) : Val :=
  .scalar ⟨width, false, BitVec.ofNat 128 n⟩

def returned (v : Val) : TerminalOut := .returned ⟨v, ⟨[]⟩⟩

noncomputable def Returns (p : Program) (args : List Val) (post : TerminalOut → Prop) : Prop :=
  SatisfiesPost p { args := args } post ∧
    ¬ Diverges p { args := args } ∧
    ∃ out, Behavior p { args := args } out ∧ post out

def Honest (t u code : Nat) : Prop :=
  (code = 0 ↔ t = 0 ∧ u = 0) ∧
    (0 < t → code = 2) ∧
    (t = 0 ∧ 0 < u → code = 1)

-- Gregorian divisibility stated in mathematical integers, including BCE years.
def GregorianLeap (y : Int) : Prop :=
  intEmod y 400 = 0 ∨ (intEmod y 4 = 0 ∧ intEmod y 100 ≠ 0)

-- The table is January through December of a common year.
def commonYear : List Nat := [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

def GregorianDays (y : Int) (m d : Nat) : Prop :=
  (1 ≤ m ∧ m ≤ 12 →
    28 ≤ d ∧ d ≤ 31 ∧
      ∃ base, commonYear[m - 1]? = some base ∧
        (m = 2 ∧ GregorianLeap y → d = base + 1) ∧
        (¬ (m = 2 ∧ GregorianLeap y) → d = base)) ∧
  ((m = 0 ∨ 12 < m) → d = 30)

noncomputable def Honesty (p : Program) : Prop :=
  ∀ t u : Nat, t < 2^64 → u < 2^64 →
    Returns p [unsigned .i64 t, unsigned .i64 u]
      (fun out => ∃ code, out = returned (unsigned .i8 code) ∧ Honest t u code)

-- Quantify over all i32 bit patterns, interpreted as signed mathematical years.
def yearArg (bits : BitVec 32) : Val :=
  .scalar ⟨.i32, true, BitVec.ofNat 128 bits.toNat⟩

noncomputable def LeapCorrect (p : Program) : Prop :=
  ∀ bits : BitVec 32,
    Returns p [yearArg bits]
      (fun out => ∃ leap : Bool, out = returned (.bool leap) ∧
        (leap = true ↔ GregorianLeap (bvToInt bits)))

noncomputable def Calendar (p : Program) : Prop :=
  ∀ (bits : BitVec 32) (m : Nat), m < 2^32 →
    Returns p [yearArg bits, unsigned .i32 m]
      (fun out => ∃ d, out = returned (unsigned .i32 d) ∧ GregorianDays (bvToInt bits) m d)

noncomputable def ForBody (p : Program) (name : String) (contract : Program → Prop) : Prop :=
  ∃ id, (p.bodies[id]?.map Body.identity) = some name ∧ contract (entryProgForBody p id)

noncomputable def specs : Specs :=
  ⟨fun _ _ => True, fun p =>
    ForBody p "rust-path-v1::compute_verdict_code" Honesty ∧
    ForBody p "rust-path-v1::is_leap_year" LeapCorrect ∧
    ForBody p "rust-path-v1::days_in_month" Calendar⟩

end Spec

end
