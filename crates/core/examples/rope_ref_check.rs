//! Dev tool (not shipped: a cargo example, never built by `cargo build -p artificer-cli`):
//! teacher-forced top-10 logprobs against the llama.cpp reference, for the Llama 3.x
//! `rope_freqs.weight` work (0.1.2).
//!
//! Usage:
//!   cargo run --release --example rope_ref_check [--features cuda] -- \
//!       MODEL.gguf REF.json OUT_engine.json [--backend cpu|cuda] [--prompts p1_short,p3_long]
//!       [--ctx N] [--force-unit-rope-freqs]
//!
//! For each prompt in REF.json (`{"prompts": {name: {"prompt_ids": [...], "greedy_ids": [...],
//! "steps": [...]}}}`): prefill `prompt_ids` (fed as given, BOS included, no re-tokenizing),
//! record step 0, then feed `greedy_ids[s - 1]` and record step s (teacher forcing), for
//! `len(steps)` steps. Each step stores the top-10 `[id, logprob]` with logprob =
//! log_softmax(logits) over the full vocab (f64 accumulation). Output, as compare.py expects:
//!   {"prompts": {name: {"steps": [{"top": [[id, logprob], ...]}, ...]}}, "meta": {...}}
//!
//! `--force-unit-rope-freqs` (or `ARTIFICER_FORCE_UNIT_ROPE_FREQS=1`) is the negative control:
//! it drops the model's `rope_freqs.weight` before running, which is the same arithmetic as
//! all-ones factors (bit-identical, see `ops::rope_ff_tests`), i.e. the pre-0.1.2 RoPE.
use std::process::ExitCode;

use artificer_core::{create_backend, BackendKind, ForwardScratch, KvCache, LlamaModel, SsmCache};
use serde_json::{json, Map, Value};

const TOP_K: usize = 10;

/// Top-`TOP_K` `[id, logprob]`, logprob = log_softmax over the full vocab.
fn top_logprobs(l: &[f32]) -> Value {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + l.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
    let mut idx: Vec<usize> = (0..l.len()).collect();
    let k = TOP_K.min(l.len());
    idx.select_nth_unstable_by(k - 1, |&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
    Value::Array(
        idx.into_iter()
            .map(|i| json!([i, l[i] as f64 - lse]))
            .collect(),
    )
}

fn ids(v: &Value, what: &str) -> Result<Vec<u32>, String> {
    v.as_array()
        .ok_or(format!("{what}: not an array"))?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|n| n as u32)
                .ok_or(format!("{what}: non-integer id"))
        })
        .collect()
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rope_ref_check: {e}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        eprintln!(
            "usage: rope_ref_check MODEL.gguf REF.json OUT.json [--backend cpu|cuda] \
             [--prompts a,b] [--ctx N] [--force-unit-rope-freqs]"
        );
        return Err("missing arguments".into());
    }
    let (model_path, ref_path, out_path) = (&a[0], &a[1], &a[2]);
    let mut backend = BackendKind::Cpu;
    let mut only: Option<Vec<String>> = None;
    let mut ctx: Option<u32> = None;
    let mut unit = std::env::var("ARTIFICER_FORCE_UNIT_ROPE_FREQS").is_ok_and(|v| v == "1");
    let mut i = 3;
    while i < a.len() {
        let val = |i: usize| a.get(i + 1).ok_or(format!("{} needs a value", a[i]));
        match a[i].as_str() {
            "--backend" => {
                backend = match val(i)?.as_str() {
                    "cpu" => BackendKind::Cpu,
                    "cuda" => BackendKind::Cuda,
                    o => return Err(format!("--backend {o}: expected cpu or cuda").into()),
                };
                i += 1;
            }
            "--prompts" => {
                only = Some(val(i)?.split(',').map(str::to_owned).collect());
                i += 1;
            }
            "--ctx" => {
                ctx = Some(val(i)?.parse()?);
                i += 1;
            }
            "--force-unit-rope-freqs" => unit = true,
            o => return Err(format!("unknown arg {o}").into()),
        }
        i += 1;
    }

    let reference: Value = serde_json::from_str(&std::fs::read_to_string(ref_path)?)?;
    let prompts = reference["prompts"]
        .as_object()
        .ok_or("REF.json: no \"prompts\" object")?;
    let mut jobs = Vec::new();
    for (name, p) in prompts {
        if only.as_ref().is_some_and(|o| !o.contains(name)) {
            continue;
        }
        let prompt = ids(&p["prompt_ids"], &format!("{name}.prompt_ids"))?;
        let greedy = ids(&p["greedy_ids"], &format!("{name}.greedy_ids"))?;
        let steps = p["steps"].as_array().map_or(greedy.len(), Vec::len);
        if prompt.is_empty() || steps == 0 || greedy.len() + 1 < steps {
            return Err(format!(
                "{name}: need prompt ids and >= steps - 1 greedy ids ({} prompt, {} greedy, {steps} steps)",
                prompt.len(),
                greedy.len()
            )
            .into());
        }
        jobs.push((name.clone(), prompt, greedy, steps));
    }
    if let Some(o) = &only {
        for n in o {
            if !jobs.iter().any(|j| &j.0 == n) {
                return Err(format!("--prompts: {n} not in REF.json").into());
            }
        }
    }
    if jobs.is_empty() {
        return Err("no prompts to run".into());
    }

    let mut model = LlamaModel::load(model_path)?;
    let had_factors = model.rope_freqs.is_some();
    if unit {
        // Negative control: == all-ones factors == plain RoPE.
        model.rope_freqs = None;
    }
    let need = jobs.iter().map(|j| j.1.len() + j.3).max().unwrap_or(0) as u32;
    model.config.n_ctx = ctx.unwrap_or(need);
    if (model.config.n_ctx) < need {
        return Err(format!(
            "--ctx {} < longest prompt + steps ({need})",
            model.config.n_ctx
        )
        .into());
    }
    let be = create_backend(backend)?;
    eprintln!(
        "model={model_path} arch={} backend={backend:?} rope_freqs={} force_unit={unit} n_ctx={}",
        model.config.arch_str,
        if had_factors { "present" } else { "absent" },
        model.config.n_ctx
    );
    if unit && !had_factors {
        eprintln!(
            "warning: --force-unit-rope-freqs has no effect (model has no rope_freqs.weight)"
        );
    }
    let mut hs = ForwardScratch::new(&model);

    let mut out = Map::new();
    for (name, prompt, greedy, steps) in &jobs {
        let t0 = std::time::Instant::now();
        let mut cache = KvCache::new(&model.config);
        let mut ssm = model
            .config
            .ssm
            .map(|_| SsmCache::from_model(&model))
            .transpose()?;
        let mut rows = Vec::with_capacity(*steps);
        let l0 = model.prefill(prompt, 0, &mut cache, ssm.as_mut(), &mut hs, be.as_ref())?;
        rows.push(json!({ "top": top_logprobs(l0) }));
        for s in 1..*steps {
            let l = model
                .forward(
                    greedy[s - 1],
                    prompt.len() + s - 1,
                    &mut cache,
                    ssm.as_mut(),
                    &mut hs,
                    true,
                    be.as_ref(),
                )?
                .ok_or("forward returned no logits")?;
            rows.push(json!({ "top": top_logprobs(l) }));
        }
        eprintln!(
            "{name}: prompt {} steps {steps} in {:.1} s",
            prompt.len(),
            t0.elapsed().as_secs_f64()
        );
        out.insert(name.clone(), json!({ "steps": rows }));
    }
    let doc = json!({
        "prompts": out,
        "meta": {
            "tool": "artificer-core example rope_ref_check",
            "model": model_path,
            "backend": format!("{backend:?}"),
            "rope_freqs_in_model": had_factors,
            "force_unit_rope_freqs": unit,
            "n_ctx": model.config.n_ctx,
        }
    });
    std::fs::write(out_path, serde_json::to_string(&doc)?)?;
    eprintln!("wrote {out_path}");
    Ok(())
}
