//! A/B of the single path under an `.ilora` persona across engine builds. Loads the model (GPU): run by hand, never in
//! tests.
//!
//! cargo run --release --example persona_ab -- --adapter PATH.ilora [--model PATH] [--dspark PATH] [--policy P] [-n 128]
//!
//! It uses only calls that predate branch `multi-persona`, so the same file builds on an older engine (copy it into that
//! tree's `examples/`). Run it on both builds and diff the output with the `ms` fields stripped. The hook (strength 1.0)
//! sits in the engine throughout. Session 1: prefill, then `generate` (with DSpark, the dense verify at T = 1..K+1).
//! Session 2: the same prefill, then the T = 1 dense verify chain (no think steering: use a policy without dyn_think).

use inkling::api::{Inkling, LoadCfg, Sampling};
use inkling::persona::{PersonaAdapter, PersonaHook, PersonaParts};

fn arg(name: &str, dflt: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()).unwrap_or_else(|| dflt.to_string())
}

fn main() {
    let cfg = LoadCfg {
        model: arg("--model", "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"),
        dspark: Some(arg("--dspark", "/Users/tima/erisinky/models/varloop-mtp.safetensors")),
        ctx: arg("--ctx", "16384").parse().unwrap(),
        policy: arg("--policy", "4L+ws5p+dspark"),
    };
    let n: usize = arg("-n", "128").parse().unwrap();
    let (mut ink, info) = Inkling::load(&cfg).expect("load");
    println!("policy {} loops {} dspark {} applied {:?}", cfg.policy, info.loops, info.dspark, info.applied);
    ink.set_spec_k(3);
    let ad = PersonaAdapter::load(&ink.eng, &arg("--adapter", "")).expect("--adapter PATH.ilora");
    let mut hook = PersonaHook::new(&ink.eng, ad, PersonaAdapter::empty(&ink.eng, "none"));
    hook.set_blend(&ink.eng, 0.0, 1.0, PersonaParts::All);
    ink.eng.attach_persona(hook);
    let prompt = ink.encode(
        "<|message_system|><|content_text|>Thinking effort level: 1<|end_message|><|message_user|><|content_text|>\
         Write a Rust function that returns the n-th Fibonacci number iteratively, then explain its complexity.<|end_message|>",
        true,
    );
    let s = Sampling { temp: 0.0, top_p: 1.0, top_k: 0 };
    let eos = ink.eos();
    let home = ink.current();

    let id = ink.new_session(prompt.len() + n + 256).expect("new_session");
    ink.switch(id).expect("switch");
    let f = ink.prefill(&prompt).expect("prefill");
    let g = ink.generate(f.greedy, n, &s, &mut |t| t != eos).expect("generate");
    println!("generate: prefill greedy {} end {} steps {} toks {:?} (ms {:.0})", f.greedy, g.end_pos, g.steps, g.toks, g.wall_ms);
    ink.switch(home).expect("switch");
    ink.drop_session(id).expect("drop");

    let id = ink.new_session(prompt.len() + n + 256).expect("new_session");
    ink.switch(id).expect("switch");
    let f = ink.prefill(&prompt).expect("prefill");
    let (mut toks, mut cur, mut pos) = (vec![f.greedy], f.greedy, ink.fed());
    while toks.len() < n && cur != eos {
        let (t64, _) = ink.eng.verify_tokens_dense(pos, &[cur], false);
        ink.eng.commit_verify_dense(pos, 1);
        cur = t64[0].ids[0];
        toks.push(cur);
        pos += 1;
    }
    println!("T=1 chain: toks {toks:?}");
    ink.switch(home).expect("switch");
    ink.drop_session(id).expect("drop");
}
