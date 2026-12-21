//! Byte-level incremental RFC 8259 JSON-object FSM logit mask for tool-call sections.
//!
//! Active **exclusively** between `<|content_invoke_tool_json|>` and `<|end_message|>`:
//! - Outside tool-call JSON (`!fsm.is_active()`), every path short-circuits in O(1) with zero overhead.
//! - Inside tool-call JSON, only tokens whose decoded UTF-8 bytes advance a valid RFC 8259 JSON object
//!   are permitted; `<|end_message|>` is permitted **only** in the accepting `Done` state (outer `{` closed).
//! - Rejects premature `<|end_message|>` (EOF while parsing an object), dropped closing quotes, invalid
//!   string escapes (`\d`, `\}`, raw control bytes `< 0x20`), trailing commas, and surplus trailing braces (`}}}`).
//! - When `target_top64` contains zero legal continuations, widens cleanly via deterministic guaranteed-legal
//!   fallback tokens (or full-vocab scan when full logits are available).

use crate::spec::TopKLogits;
use crate::tokenizer::Tokenizer;

const MAX_NESTING: usize = 32;
/// Hard ceiling on consecutive structural whitespace bytes outside JSON strings during candidate generation
/// (supports 11+ levels of 4-space pretty-printed JSON while staying strictly below think-close's 64-byte guard).
const MAX_STRUCTURAL_WS: u8 = 48;

/// Immutable vocabulary table for fast zero-allocation JSON token validation.
pub struct JsonVocab {
    pub tool_json_id: u32,
    pub end_msg_id: u32,
    /// Decoded raw bytes for each non-special token ID (empty for special tokens).
    pub bytes: Vec<Vec<u8>>,
    pub is_special: Vec<bool>,
    /// Single-byte token IDs (`0..=255`) from the BPE byte alphabet.
    pub byte_to_id: [u32; 256],
}

impl JsonVocab {
    /// Build a `JsonVocab` from a loaded `Tokenizer`.
    /// Returns `None` if the tokenizer does not define both `<|content_invoke_tool_json|>` and `<|end_message|>`.
    pub fn from_tokenizer(tok: &Tokenizer) -> Option<Self> {
        let tj = tok.encode("<|content_invoke_tool_json|>", true);
        let em = tok.encode("<|end_message|>", true);
        if tj.len() != 1 || em.len() != 1 {
            return None;
        }
        let tool_json_id = tj[0];
        let end_msg_id = em[0];
        if !tok.is_special(tool_json_id) || !tok.is_special(end_msg_id) {
            return None;
        }
        let nv = tok.vocab_size();
        let mut bytes = Vec::with_capacity(nv);
        let mut is_special = Vec::with_capacity(nv);
        let mut byte_to_id = [u32::MAX; 256];
        for id in 0..nv as u32 {
            let sp = tok.is_special(id);
            is_special.push(sp);
            if sp {
                bytes.push(Vec::new());
            } else {
                let b = tok.decode_bytes(id);
                if b.len() == 1 && byte_to_id[b[0] as usize] == u32::MAX {
                    byte_to_id[b[0] as usize] = id;
                }
                bytes.push(b);
            }
        }
        // Ensure every single-byte structural ASCII token is resolvable.
        for &ch in b"{}[]:,\"\\0ntruefals " {
            if byte_to_id[ch as usize] == u32::MAX {
                return None;
            }
        }
        Some(JsonVocab { tool_json_id, end_msg_id, bytes, is_special, byte_to_id })
    }

    #[cfg(test)]
    pub(crate) fn for_test(tokens: Vec<(Vec<u8>, bool)>, tool_json_id: u32, end_msg_id: u32) -> Self {
        let mut byte_to_id = [u32::MAX; 256];
        let mut bytes = Vec::with_capacity(tokens.len());
        let mut is_special = Vec::with_capacity(tokens.len());
        for (i, (b, sp)) in tokens.into_iter().enumerate() {
            is_special.push(sp);
            if !sp && b.len() == 1 && byte_to_id[b[0] as usize] == u32::MAX {
                byte_to_id[b[0] as usize] = i as u32;
            }
            bytes.push(if sp { Vec::new() } else { b });
        }
        JsonVocab { tool_json_id, end_msg_id, bytes, is_special, byte_to_id }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JsonState {
    ExpectOpenBrace,
    ObjectKeyOrEnd,
    ObjectKey,
    ExpectColon,
    ExpectValue,
    ArrayValOrEnd,
    AfterValue,
    InString { is_key: bool, utf8_rem: u8 },
    InStringEscape { is_key: bool },
    InStringUnicode { is_key: bool, rem: u8 },
    NumAfterMinus,
    NumZero,
    NumInt,
    NumFracStart,
    NumFrac,
    NumExpSign,
    NumExpStart,
    NumExp,
    /// Remaining literal bytes in `rem[..len]` (e.g. `rue`, `alse`, `ull`).
    Literal { rem: [u8; 4], len: u8, idx: u8 },
    Done,
}

/// Compact `Copy` byte-level incremental RFC 8259 JSON-object FSM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JsonObjectFsm {
    active: bool,
    state: JsonState,
    stack: [Container; MAX_NESTING],
    depth: u8,
    ws_run: u8,
}

impl Default for JsonObjectFsm {
    fn default() -> Self {
        Self::inactive()
    }
}

impl JsonObjectFsm {
    pub const fn inactive() -> Self {
        JsonObjectFsm {
            active: false,
            state: JsonState::ExpectOpenBrace,
            stack: [Container::Object; MAX_NESTING],
            depth: 0,
            ws_run: 0,
        }
    }

    pub const fn active_start() -> Self {
        JsonObjectFsm {
            active: true,
            state: JsonState::ExpectOpenBrace,
            stack: [Container::Object; MAX_NESTING],
            depth: 0,
            ws_run: 0,
        }
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub const fn is_accepting(&self) -> bool {
        self.active && matches!(self.state, JsonState::Done)
    }

    /// Reconstruct active FSM state from trailing session history (e.g. when prefill/reopen opened
    /// `<|content_invoke_tool_json|>` before `generate` began).
    pub fn from_history(vocab: &JsonVocab, hist: &[u32]) -> Self {
        let mut open_idx = None;
        for (i, &t) in hist.iter().enumerate().rev() {
            if t == vocab.end_msg_id {
                return Self::inactive();
            }
            if t == vocab.tool_json_id {
                open_idx = Some(i);
                break;
            }
        }
        let Some(start) = open_idx else {
            return Self::inactive();
        };
        let mut fsm = Self::active_start();
        for &t in &hist[start + 1..] {
            fsm.observe_token(vocab, t);
            if !fsm.active {
                break;
            }
        }
        fsm
    }

    /// Advance the FSM with a committed token.
    pub fn observe_token(&mut self, vocab: &JsonVocab, tok: u32) {
        if tok == vocab.tool_json_id {
            *self = Self::active_start();
            return;
        }
        if !self.active {
            return;
        }
        if tok == vocab.end_msg_id {
            self.active = false;
            return;
        }
        if vocab.is_special.get(tok as usize).copied().unwrap_or(true) {
            self.active = false;
            return;
        }
        let bytes = match vocab.bytes.get(tok as usize) {
            Some(b) if !b.is_empty() => b.as_slice(),
            _ => return,
        };
        for &b in bytes {
            if !self.step_byte_inner(b, false) {
                // Unexpected history/prefill byte: fail safe by deactivating rather than deadlocking.
                self.active = false;
                return;
            }
        }
    }

    /// Whether `tok` is a legal continuation from the current FSM state.
    #[inline]
    pub fn can_accept_token(&self, vocab: &JsonVocab, tok: u32) -> bool {
        if !self.active {
            return true;
        }
        if tok == vocab.end_msg_id {
            return matches!(self.state, JsonState::Done);
        }
        if vocab.is_special.get(tok as usize).copied().unwrap_or(true) {
            return false;
        }
        let bytes = match vocab.bytes.get(tok as usize) {
            Some(b) if !b.is_empty() => b.as_slice(),
            _ => return false,
        };
        let mut sim = *self;
        for &b in bytes {
            if !sim.step_byte(b) {
                return false;
            }
        }
        true
    }

    /// Deterministic guaranteed-legal single token for widening fallback when `target_top64` has
    /// zero legal continuations. Always advances toward closing the JSON object cleanly.
    pub fn fallback_token(&self, vocab: &JsonVocab) -> u32 {
        let ch = match self.state {
            JsonState::Done => return vocab.end_msg_id,
            JsonState::ExpectOpenBrace => b'{',
            JsonState::ObjectKeyOrEnd => b'}',
            JsonState::ObjectKey => b'"',
            JsonState::ExpectColon => b':',
            JsonState::ExpectValue => b'n', // starts `null`
            JsonState::ArrayValOrEnd => b']',
            JsonState::AfterValue | JsonState::NumZero | JsonState::NumInt | JsonState::NumFrac | JsonState::NumExp => {
                match self.top_container() {
                    Some(Container::Object) => b'}',
                    Some(Container::Array) => b']',
                    None => return vocab.end_msg_id,
                }
            }
            JsonState::InString { utf8_rem, .. } => {
                if utf8_rem > 0 {
                    0x80 // valid UTF-8 continuation byte
                } else {
                    b'"'
                }
            }
            JsonState::InStringEscape { .. } => b'\\',
            JsonState::InStringUnicode { .. } => b'0',
            JsonState::NumAfterMinus | JsonState::NumFracStart | JsonState::NumExpSign | JsonState::NumExpStart => b'0',
            JsonState::Literal { rem, idx, .. } => rem[idx as usize],
        };
        vocab.byte_to_id[ch as usize]
    }

    /// Filter a GPU `TopKLogits` row in-place to legal JSON continuations.
    /// Zero overhead when `!self.active`; falls back cleanly to `fallback_token` if top-64 has 0 legal entries.
    pub fn mask_topk(&self, vocab: &JsonVocab, row: &TopKLogits) -> TopKLogits {
        if !self.active {
            return row.clone();
        }
        let mut out = TopKLogits::default();
        let mut n = 0usize;
        for i in 0..row.k.min(64) {
            let id = row.ids[i];
            let val = row.vals[i];
            if id != u32::MAX && val.is_finite() && self.can_accept_token(vocab, id) {
                out.ids[n] = id;
                out.vals[n] = val;
                n += 1;
            }
        }
        if n == 0 {
            out.ids[0] = self.fallback_token(vocab);
            out.vals[0] = 0.0;
            n = 1;
        }
        out.k = n;
        out
    }

    /// Mask a full-vocabulary logits slice (`first_token` / `generate_plain`) when active.
    /// Guarantees at least one finite legal token (widening to full vocab naturally!).
    pub fn mask_full_logits(&self, vocab: &JsonVocab, logits: &[f32]) -> Vec<f32> {
        let mut out = vec![f32::NEG_INFINITY; logits.len()];
        let mut any = false;
        for (id, &val) in logits.iter().enumerate() {
            if val.is_finite() && self.can_accept_token(vocab, id as u32) {
                out[id] = val;
                any = true;
            }
        }
        if !any {
            let fb = self.fallback_token(vocab) as usize;
            if fb < out.len() {
                out[fb] = 0.0;
            }
        }
        out
    }

    #[inline]
    fn top_container(&self) -> Option<Container> {
        if self.depth == 0 { None } else { Some(self.stack[self.depth as usize - 1]) }
    }

    #[inline]
    fn push_container(&mut self, c: Container) -> bool {
        if (self.depth as usize) >= MAX_NESTING {
            return false;
        }
        self.stack[self.depth as usize] = c;
        self.depth += 1;
        true
    }

    #[inline]
    fn pop_container(&mut self, expected: Container) -> bool {
        if self.depth == 0 || self.stack[self.depth as usize - 1] != expected {
            return false;
        }
        self.depth -= 1;
        self.state = if self.depth == 0 { JsonState::Done } else { JsonState::AfterValue };
        true
    }

    #[inline]
    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }

    fn start_value(&mut self, b: u8) -> bool {
        match b {
            b'{' => {
                if !self.push_container(Container::Object) {
                    return false;
                }
                self.state = JsonState::ObjectKeyOrEnd;
                true
            }
            b'[' => {
                if !self.push_container(Container::Array) {
                    return false;
                }
                self.state = JsonState::ArrayValOrEnd;
                true
            }
            b'"' => {
                self.state = JsonState::InString { is_key: false, utf8_rem: 0 };
                true
            }
            b'-' => {
                self.state = JsonState::NumAfterMinus;
                true
            }
            b'0' => {
                self.state = JsonState::NumZero;
                true
            }
            b'1'..=b'9' => {
                self.state = JsonState::NumInt;
                true
            }
            b't' => {
                self.state = JsonState::Literal { rem: [b'r', b'u', b'e', 0], len: 3, idx: 0 };
                true
            }
            b'f' => {
                self.state = JsonState::Literal { rem: [b'a', b'l', b's', b'e'], len: 4, idx: 0 };
                true
            }
            b'n' => {
                self.state = JsonState::Literal { rem: [b'u', b'l', b'l', 0], len: 3, idx: 0 };
                true
            }
            _ => false,
        }
    }

    #[inline]
    fn accept_structural_ws(&mut self, enforce_cap: bool) -> bool {
        if enforce_cap && self.ws_run >= MAX_STRUCTURAL_WS {
            return false;
        }
        self.ws_run = self.ws_run.saturating_add(1);
        true
    }

    fn finish_value_delim(&mut self, b: u8, enforce_cap: bool) -> bool {
        if Self::is_ws(b) {
            if !self.accept_structural_ws(enforce_cap) {
                return false;
            }
            self.state = JsonState::AfterValue;
            return true;
        }
        self.ws_run = 0;
        match (self.top_container(), b) {
            (Some(Container::Object), b',') => {
                self.state = JsonState::ObjectKey;
                true
            }
            (Some(Container::Object), b'}') => self.pop_container(Container::Object),
            (Some(Container::Array), b',') => {
                self.state = JsonState::ExpectValue;
                true
            }
            (Some(Container::Array), b']') => self.pop_container(Container::Array),
            _ => false,
        }
    }

    /// Advance the FSM by one raw byte with candidate structural-whitespace capping enabled.
    pub fn step_byte(&mut self, b: u8) -> bool {
        self.step_byte_inner(b, true)
    }

    fn step_byte_inner(&mut self, b: u8, enforce_ws_cap: bool) -> bool {
        match self.state {
            JsonState::ExpectOpenBrace => {
                if Self::is_ws(b) {
                    self.accept_structural_ws(enforce_ws_cap)
                } else if b == b'{' {
                    self.ws_run = 0;
                    if !self.push_container(Container::Object) {
                        return false;
                    }
                    self.state = JsonState::ObjectKeyOrEnd;
                    true
                } else {
                    false
                }
            }
            JsonState::ObjectKeyOrEnd => {
                if Self::is_ws(b) {
                    self.accept_structural_ws(enforce_ws_cap)
                } else if b == b'"' {
                    self.ws_run = 0;
                    self.state = JsonState::InString { is_key: true, utf8_rem: 0 };
                    true
                } else if b == b'}' {
                    self.ws_run = 0;
                    self.pop_container(Container::Object)
                } else {
                    false
                }
            }
            JsonState::ObjectKey => {
                if Self::is_ws(b) {
                    self.accept_structural_ws(enforce_ws_cap)
                } else if b == b'"' {
                    self.ws_run = 0;
                    self.state = JsonState::InString { is_key: true, utf8_rem: 0 };
                    true
                } else {
                    false
                }
            }
            JsonState::ExpectColon => {
                if Self::is_ws(b) {
                    self.accept_structural_ws(enforce_ws_cap)
                } else if b == b':' {
                    self.ws_run = 0;
                    self.state = JsonState::ExpectValue;
                    true
                } else {
                    false
                }
            }
            JsonState::ExpectValue => {
                if Self::is_ws(b) {
                    self.accept_structural_ws(enforce_ws_cap)
                } else {
                    self.ws_run = 0;
                    self.start_value(b)
                }
            }
            JsonState::ArrayValOrEnd => {
                if Self::is_ws(b) {
                    self.accept_structural_ws(enforce_ws_cap)
                } else if b == b']' {
                    self.ws_run = 0;
                    self.pop_container(Container::Array)
                } else {
                    self.ws_run = 0;
                    self.start_value(b)
                }
            }
            JsonState::AfterValue => self.finish_value_delim(b, enforce_ws_cap),
            JsonState::InString { is_key, utf8_rem } => {
                if utf8_rem > 0 {
                    if (b & 0xC0) == 0x80 {
                        self.state = JsonState::InString { is_key, utf8_rem: utf8_rem - 1 };
                        true
                    } else {
                        false
                    }
                } else if b == b'"' {
                    self.state = if is_key { JsonState::ExpectColon } else { JsonState::AfterValue };
                    true
                } else if b == b'\\' {
                    self.state = JsonState::InStringEscape { is_key };
                    true
                } else if b < 0x20 {
                    // RFC 8259 forbids unescaped control characters 0x00..=0x1F inside strings.
                    false
                } else if b < 0x80 {
                    true
                } else if (0xC2..=0xDF).contains(&b) {
                    self.state = JsonState::InString { is_key, utf8_rem: 1 };
                    true
                } else if (0xE0..=0xEF).contains(&b) {
                    self.state = JsonState::InString { is_key, utf8_rem: 2 };
                    true
                } else if (0xF0..=0xF4).contains(&b) {
                    self.state = JsonState::InString { is_key, utf8_rem: 3 };
                    true
                } else {
                    false
                }
            }
            JsonState::InStringEscape { is_key } => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.state = JsonState::InString { is_key, utf8_rem: 0 };
                    true
                }
                b'u' => {
                    self.state = JsonState::InStringUnicode { is_key, rem: 4 };
                    true
                }
                _ => false,
            },
            JsonState::InStringUnicode { is_key, rem } => {
                if b.is_ascii_hexdigit() {
                    if rem <= 1 {
                        self.state = JsonState::InString { is_key, utf8_rem: 0 };
                    } else {
                        self.state = JsonState::InStringUnicode { is_key, rem: rem - 1 };
                    }
                    true
                } else {
                    false
                }
            }
            JsonState::NumAfterMinus => match b {
                b'0' => {
                    self.state = JsonState::NumZero;
                    true
                }
                b'1'..=b'9' => {
                    self.state = JsonState::NumInt;
                    true
                }
                _ => false,
            },
            JsonState::NumZero => match b {
                b'.' => {
                    self.state = JsonState::NumFracStart;
                    true
                }
                b'e' | b'E' => {
                    self.state = JsonState::NumExpSign;
                    true
                }
                _ => self.finish_value_delim(b, enforce_ws_cap),
            },
            JsonState::NumInt => match b {
                b'0'..=b'9' => true,
                b'.' => {
                    self.state = JsonState::NumFracStart;
                    true
                }
                b'e' | b'E' => {
                    self.state = JsonState::NumExpSign;
                    true
                }
                _ => self.finish_value_delim(b, enforce_ws_cap),
            },
            JsonState::NumFracStart => {
                if b.is_ascii_digit() {
                    self.state = JsonState::NumFrac;
                    true
                } else {
                    false
                }
            }
            JsonState::NumFrac => match b {
                b'0'..=b'9' => true,
                b'e' | b'E' => {
                    self.state = JsonState::NumExpSign;
                    true
                }
                _ => self.finish_value_delim(b, enforce_ws_cap),
            },
            JsonState::NumExpSign => match b {
                b'+' | b'-' => {
                    self.state = JsonState::NumExpStart;
                    true
                }
                b'0'..=b'9' => {
                    self.state = JsonState::NumExp;
                    true
                }
                _ => false,
            },
            JsonState::NumExpStart => {
                if b.is_ascii_digit() {
                    self.state = JsonState::NumExp;
                    true
                } else {
                    false
                }
            }
            JsonState::NumExp => match b {
                b'0'..=b'9' => true,
                _ => self.finish_value_delim(b, enforce_ws_cap),
            },
            JsonState::Literal { rem, len, idx } => {
                if b == rem[idx as usize] {
                    if idx + 1 >= len {
                        self.state = JsonState::AfterValue;
                    } else {
                        self.state = JsonState::Literal { rem, len, idx: idx + 1 };
                    }
                    true
                } else {
                    false
                }
            }
            JsonState::Done => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vocab() -> JsonVocab {
        let mut toks: Vec<(Vec<u8>, bool)> = (0u8..=255).map(|b| (vec![b], false)).collect();
        let tj = toks.len() as u32;
        toks.push((b"<|content_invoke_tool_json|>".to_vec(), true));
        let em = toks.len() as u32;
        toks.push((b"<|end_message|>".to_vec(), true));
        // Multi-byte / multi-char realistic BPE tokens:
        toks.push((b"{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}".to_vec(), false)); // 258
        toks.push((b"}}}".to_vec(), false)); // 259 (surplus brace!)
        toks.push((b"\\d".to_vec(), false)); // 260 (invalid escape!)
        toks.push((b"\\n".to_vec(), false)); // 261 (valid escape!)
        toks.push((b"\"}}".to_vec(), false)); // 262
        JsonVocab::for_test(toks, tj, em)
    }

    fn feed_str(fsm: &mut JsonObjectFsm, s: &str) -> bool {
        for &b in s.as_bytes() {
            if !fsm.step_byte(b) {
                return false;
            }
        }
        true
    }

    #[test]
    fn forbids_premature_end_message_and_surplus_braces() {
        let v = test_vocab();
        let mut fsm = JsonObjectFsm::inactive();
        assert!(!fsm.is_active());
        assert!(fsm.can_accept_token(&v, v.end_msg_id), "inactive FSM never constrains outside tool_json");

        fsm.observe_token(&v, v.tool_json_id);
        assert!(fsm.is_active());
        assert!(!fsm.can_accept_token(&v, v.end_msg_id), "empty object cannot close");
        assert!(feed_str(&mut fsm, r#"{"name":"onto_oracle","arguments":{"verb":"ask","args":"files""#));
        // Missing two closing braces -> premature <|end_message|> MUST be forbidden!
        assert!(!fsm.can_accept_token(&v, v.end_msg_id));
        // Fallback token closes inner object with `}`!
        assert_eq!(fsm.fallback_token(&v), v.byte_to_id[b'}' as usize]);
        assert!(fsm.step_byte(b'}'));
        assert!(!fsm.can_accept_token(&v, v.end_msg_id), "still missing outer brace");
        assert!(fsm.step_byte(b'}'));
        assert!(fsm.is_accepting());
        assert!(fsm.can_accept_token(&v, v.end_msg_id), "complete object may close");
        // Surplus trailing brace MUST be forbidden!
        assert!(!fsm.can_accept_token(&v, v.byte_to_id[b'}' as usize]));
        assert!(!fsm.can_accept_token(&v, 259));

        fsm.observe_token(&v, v.end_msg_id);
        assert!(!fsm.is_active());
    }

    #[test]
    fn rejects_invalid_escapes_and_raw_control_chars_while_allowing_utf8() {
        let v = test_vocab();
        let mut fsm = JsonObjectFsm::active_start();
        assert!(feed_str(&mut fsm, r#"{"code":"hello "#));
        // Raw newline inside JSON string forbidden; `\n` allowed; `\d` forbidden!
        assert!(!fsm.can_accept_token(&v, v.byte_to_id[b'\n' as usize]));
        assert!(fsm.can_accept_token(&v, 261)); // `\n`
        assert!(!fsm.can_accept_token(&v, 260)); // `\d`
        // Multi-byte UTF-8 split across tokens (`€` = E2 82 AC):
        assert!(fsm.step_byte(0xE2));
        assert!(!fsm.can_accept_token(&v, v.byte_to_id[b'"' as usize]), "cannot close mid-UTF-8 char");
        assert!(fsm.step_byte(0x82));
        assert!(fsm.step_byte(0xAC));
        assert!(fsm.can_accept_token(&v, v.byte_to_id[b'"' as usize]));
        assert!(feed_str(&mut fsm, r#"\u0041","n":-12.5e+2,"ok":true,"arr":[null,false,0]}"#));
        assert!(fsm.is_accepting());
    }

    #[test]
    fn widens_cleanly_when_top64_has_zero_legal_tokens() {
        let v = test_vocab();
        let mut fsm = JsonObjectFsm::active_start();
        assert!(feed_str(&mut fsm, r#"{"name":"read_file","args":{"path":"x.py""#));
        // Top-64 contains ONLY premature <|end_message|> (exact Sheriff EOF bug!).
        let mut row = TopKLogits::default();
        row.ids[0] = v.end_msg_id;
        row.vals[0] = 15.0;
        row.k = 1;
        let masked = fsm.mask_topk(&v, &row);
        assert_eq!(masked.k, 1);
        assert_eq!(masked.ids[0], v.byte_to_id[b'}' as usize], "must widen to closing brace");
    }

    #[test]
    fn reconstructs_from_history_across_reopen() {
        let v = test_vocab();
        let hist = vec![
            v.byte_to_id[b'h' as usize],
            v.tool_json_id,
            v.byte_to_id[b'{' as usize],
        ];
        let fsm = JsonObjectFsm::from_history(&v, &hist);
        assert!(fsm.is_active());
        assert!(!fsm.is_accepting());
        assert!(fsm.can_accept_token(&v, v.byte_to_id[b'"' as usize]));
        assert!(fsm.can_accept_token(&v, v.byte_to_id[b'}' as usize]));
        assert!(!fsm.can_accept_token(&v, v.end_msg_id));

        let closed = vec![v.tool_json_id, 258, v.end_msg_id];
        assert!(!JsonObjectFsm::from_history(&v, &closed).is_active());
    }

    #[test]
    fn forbids_trailing_whitespace_after_root_close_and_forces_end_message() {
        let v = test_vocab();
        let mut fsm = JsonObjectFsm::active_start();
        assert!(feed_str(&mut fsm, r#"{"name":"onto_oracle","args":{"verb":"note"}}"#));
        assert!(fsm.is_accepting());
        assert!(!fsm.can_accept_token(&v, v.byte_to_id[b'\n' as usize]), "trailing newline after root close must be forbidden");
        assert!(!fsm.can_accept_token(&v, v.byte_to_id[b' ' as usize]), "trailing space after root close must be forbidden");
        assert!(fsm.can_accept_token(&v, v.end_msg_id), "<|end_message|> must be accepted immediately");
        let mut row = TopKLogits::default();
        row.ids[0] = v.byte_to_id[b'\n' as usize];
        row.vals[0] = 20.0;
        row.ids[1] = v.byte_to_id[b' ' as usize];
        row.vals[1] = 18.0;
        row.k = 2;
        let masked = fsm.mask_topk(&v, &row);
        assert_eq!(masked.k, 1);
        assert_eq!(masked.ids[0], v.end_msg_id, "must force <|end_message|> when top-k is only trailing whitespace");
    }

    #[test]
    fn reconstructs_from_history_beyond_4096_tokens_and_caps_structural_ws() {
        let v = test_vocab();
        let mut hist = vec![v.tool_json_id, v.byte_to_id[b'{' as usize], v.byte_to_id[b'"' as usize], v.byte_to_id[b'x' as usize], v.byte_to_id[b'"' as usize], v.byte_to_id[b':' as usize], v.byte_to_id[b'"' as usize]];
        // Simulate a 5,000-token write_file payload inside a JSON string (> 4096 tokens!).
        hist.extend(std::iter::repeat(v.byte_to_id[b'a' as usize]).take(5000));
        let mut fsm = JsonObjectFsm::from_history(&v, &hist);
        assert!(fsm.is_active(), "must remain active past 4096 tokens inside open tool_json");
        assert!(!fsm.can_accept_token(&v, v.end_msg_id));
        assert!(fsm.step_byte(b'"'));
        // Cap consecutive structural whitespace outside strings at MAX_STRUCTURAL_WS.
        for _ in 0..MAX_STRUCTURAL_WS {
            assert!(fsm.step_byte(b' '));
        }
        assert!(!fsm.can_accept_token(&v, v.byte_to_id[b' ' as usize]), "structural whitespace run past cap must be blocked");
        assert!(fsm.step_byte(b'}'));
        assert!(fsm.is_accepting());

        // Committed history replay with > MAX_STRUCTURAL_WS spaces must NOT fail open.
        let mut hist_ws = vec![v.tool_json_id, v.byte_to_id[b'{' as usize], v.byte_to_id[b'"' as usize], v.byte_to_id[b'k' as usize], v.byte_to_id[b'"' as usize], v.byte_to_id[b':' as usize]];
        hist_ws.extend(std::iter::repeat(v.byte_to_id[b' ' as usize]).take(60));
        let fsm_ws = JsonObjectFsm::from_history(&v, &hist_ws);
        assert!(fsm_ws.is_active(), "committed prefill whitespace must never deactivate FSM");
        assert!(!fsm_ws.can_accept_token(&v, v.byte_to_id[b' ' as usize]), "further generated whitespace past cap must be blocked");
        assert!(fsm_ws.can_accept_token(&v, v.byte_to_id[b'1' as usize]), "valid JSON value after whitespace must remain legal");
    }
}
