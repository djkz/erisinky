//! Dump exact Metal post-softcap logits on a prompt (optionally with an `.ilora` adapter loaded)
//! for Metal <-> PyTorch QLoRA parity verification!

use inkling::api::{Inkling, LoadCfg};
use inkling::persona::{PersonaAdapter, PersonaHook};
use std::fs::File;
use std::io::Write;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut model = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf".to_string();
    let mut policy = "4L".to_string();
    let mut prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Explain in two sentences why sliding-window attention misses distant facts.<|end_message|><|message_model|><|content_text|>".to_string();
    let mut adapter = String::new();
    let mut out_path = "/tmp/metal_logits_ref.json".to_string();

    while let Some(a) = args.next() {
        let mut v = || args.next().expect("flag value");
        match a.as_str() {
            "-m" | "--model" => model = v(),
            "--policy" => policy = v(),
            "--prompt" => prompt = v(),
            "--adapter" => adapter = v(),
            "--out" => out_path = v(),
            other => panic!("unknown arg: {other}"),
        }
    }

    let cfg = LoadCfg { model, dspark: None, ctx: 2048, policy };
    let (mut ink, _) = Inkling::load(&cfg).expect("Inkling::load");

    if !adapter.is_empty() {
        let ad0 = PersonaAdapter::load(&ink.eng, &adapter).expect("PersonaAdapter::load");
        let ad1 = PersonaAdapter::empty(&ink.eng, "empty");
        let hook = PersonaHook::new(&ink.eng, ad0, ad1);
        ink.eng.attach_persona(hook);
        ink.eng.set_persona_blend(0.0, 1.0, inkling::persona::PersonaParts::All);
        eprintln!("[dump_logits] attached .ilora adapter: {adapter}");
    }

    let toks = ink.encode(&prompt, true);
    let fed = ink.prefill(&toks).expect("prefill");
    let sc = ink.eng.softcap;
    let nv = ink.eng.n_vocab;
    let logits: Vec<f32> = fed.logits[..nv]
        .iter()
        .map(|&x| if sc > 0.0 { sc * (x / sc).tanh() } else { x })
        .collect();

    let mut idx: Vec<usize> = (0..nv).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let top64_ids: Vec<usize> = idx[..64].to_vec();
    let top64_vals: Vec<f32> = top64_ids.iter().map(|&i| logits[i]).collect();

    eprintln!(
        "[dump_logits] prompt={} tok | top-1 id={} ({:.4}) token={:?}",
        toks.len(),
        top64_ids[0],
        top64_vals[0],
        ink.decode(&[top64_ids[0] as u32])
    );

    let mut f = File::create(&out_path).expect("create out");
    write!(f, "{{\"tokens\":{:?},\"top64_ids\":{:?},\"top64_vals\":{:?},\"last_logits\":[", toks, top64_ids, top64_vals).unwrap();
    for (i, &v) in logits.iter().enumerate() {
        if i > 0 { write!(f, ",").unwrap(); }
        write!(f, "{v:.5}").unwrap();
    }
    writeln!(f, "]}}").unwrap();
    eprintln!("[dump_logits] wrote {out_path}");
}
