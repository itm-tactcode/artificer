//! Artificer CLI — local LLM inference engine.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result};
use artificer_core::{
    avx2_enabled, avx512_enabled, avx512_vnni_enabled, current_rss_bytes, peak_rss_bytes,
    pool_workers, profile_dump, profile_env_enabled, profile_reset, render_user_chat_prompt,
    RenderedPrompt, SystemMemory,
};
use artificer_runtime::{
    cuda_feature_enabled, hide_thinking, resolve_backend_kind, vulkan_feature_enabled, BackendKind,
    Engine, EngineLoadOptions, FinishReason, GenerateConfig, StreamEvent,
};
use artificer_server::{
    generate_once_with_images, serve_blocking, serve_mcp_stdio_blocking_with, McpOptions,
    OverflowMode, ServerConfig, ServerError, VisionLimits,
};
use clap::{Parser, Subcommand};

mod run_stream;
use gguf::{GgufModel, LoadMode, LoadOptions};
use run_stream::RunStreamer;

#[derive(Parser, Debug)]
#[command(
    name = "artificer",
    version,
    about = "Artificer — local LLM inference engine (GGUF / CPU-first)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Load a GGUF file and print metadata + tensor inventory.
    Inspect {
        model: PathBuf,
        #[arg(long)]
        metadata: bool,
        #[arg(long)]
        tensors: bool,
        #[arg(long)]
        no_mmap: bool,
    },

    /// Run one-shot text generation.
    Run {
        model: PathBuf,
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = artificer_core::DEFAULT_MAX_TOKENS as usize)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 40)]
        top_k: i32,
        #[arg(long)]
        seed: Option<u64>,
        /// Stop generation when this substring appears (repeatable).
        #[arg(long = "stop")]
        stop: Vec<String>,
        /// Pass prompt through raw (skip chat template formatting).
        #[arg(long)]
        raw: bool,
        /// Hide <think>…</think> reasoning from stdout.
        #[arg(long)]
        hide_thinking: bool,
        /// Max context length (default 8192; also hard-cap for auto RAM budget).
        #[arg(long, default_value_t = 8192)]
        ctx: u32,
        /// Disable automatic context shrink to fit RAM.
        #[arg(long)]
        no_auto_ctx: bool,
        /// Store KV cache in f16 (~half RAM).
        #[arg(long)]
        kv_f16: bool,
        /// Compute backend: `cpu` (default), `cuda` (needs `--features cuda`), `vulkan` (experimental
        /// Vulkan compute backend, Phase 1; needs `--features vulkan`), or `auto` (Vulkan when
        /// available, otherwise CPU).
        /// Overrides `ARTIFICER_BACKEND` when set.
        #[arg(long, value_name = "cpu|cuda|vulkan|auto")]
        backend: Option<String>,
        #[arg(long)]
        no_mmap: bool,
        /// Allow MoE models whose family is still experimental (prints a one-line warning).
        /// Without it they are refused. CUDA refuses MoE either way.
        #[arg(long)]
        experimental_moe: bool,
        /// Image file (PNG or JPEG) to show the model with the prompt (repeatable, up to 4 by
        /// default). Needs --mmproj. The file is read here and checked like a server image.
        #[arg(long = "image", value_name = "PATH")]
        image: Vec<PathBuf>,
        #[command(flatten)]
        vision: ServeVisionArgs,
    },

    /// Benchmark prefill + decode tok/s and peak RSS.
    Bench {
        model: PathBuf,
        /// Prompt used for the timed run.
        #[arg(short, long, default_value = "What color is the sky? Explain briefly.")]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value_t = 8192)]
        ctx: u32,
        #[arg(long)]
        no_auto_ctx: bool,
        #[arg(long)]
        kv_f16: bool,
        /// Compute backend: `cpu` (default), `cuda` (needs `--features cuda`), `vulkan` (experimental
        /// Vulkan compute backend, Phase 1; needs `--features vulkan`), or `auto` (Vulkan when
        /// available, otherwise CPU).
        /// Overrides `ARTIFICER_BACKEND` when set.
        #[arg(long, value_name = "cpu|cuda|vulkan|auto")]
        backend: Option<String>,
        /// Number of timed generate passes after the warm-up(s).
        #[arg(long, default_value_t = 1)]
        runs: u32,
        /// Untimed warm-up generates in the same process before the timed runs
        /// (first-call setup: cuBLAS handle, f16 tile scratch, …). 0 = time a cold first call.
        #[arg(long, default_value_t = 1)]
        warmup: u32,
        /// Allow MoE models whose family is still experimental (prints a one-line warning).
        /// Without it they are refused. CUDA refuses MoE either way.
        #[arg(long)]
        experimental_moe: bool,
    },

    /// Start the OpenAI-compatible HTTP server (+ MCP at POST /mcp).
    Serve {
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[command(flatten)]
        security: ServeSecurityArgs,
        #[command(flatten)]
        overflow: ServeOverflowArgs,
        #[command(flatten)]
        vision: ServeVisionArgs,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Model id returned by `/v1/models` and completions.
        #[arg(long)]
        model_id: Option<String>,
        #[arg(long, default_value_t = 8192)]
        ctx: u32,
        #[arg(long)]
        no_auto_ctx: bool,
        #[arg(long)]
        kv_f16: bool,
        /// Compute backend: `cpu` (default), `cuda` (needs `--features cuda`), `vulkan` (experimental
        /// Vulkan compute backend, Phase 1; needs `--features vulkan`), or `auto` (Vulkan when
        /// available, otherwise CPU).
        /// Overrides `ARTIFICER_BACKEND` when set.
        #[arg(long, value_name = "cpu|cuda|vulkan|auto")]
        backend: Option<String>,
        /// If `--backend cuda` cannot start (no device, no cuBLAS, VRAM, or a
        /// non-CUDA build), serve on CPU and report `fallback_reason` in
        /// `GET /health` instead of exiting. Also `ARTIFICER_CPU_FALLBACK=1`.
        #[arg(long)]
        cpu_fallback: bool,
        /// Allow MoE models whose family is still experimental (prints a one-line warning).
        /// Without it they are refused. CUDA refuses MoE either way.
        #[arg(long)]
        experimental_moe: bool,
    },

    /// Run as an MCP server over stdio (JSON-RPC, newline-delimited).
    ///
    /// Tools: `chat`, `complete`. Logs go to stderr; protocol on stdin/stdout.
    Mcp {
        model: PathBuf,
        /// Model id advertised in serverInfo / tooling context.
        #[arg(long)]
        model_id: Option<String>,
        #[command(flatten)]
        overflow: McpOverflowArgs,
        #[arg(long, default_value_t = 8192)]
        ctx: u32,
        #[arg(long)]
        no_auto_ctx: bool,
        #[arg(long)]
        kv_f16: bool,
        /// Compute backend: `cpu` (default), `cuda` (needs `--features cuda`), `vulkan` (experimental
        /// Vulkan compute backend, Phase 1; needs `--features vulkan`), or `auto` (Vulkan when
        /// available, otherwise CPU).
        /// Overrides `ARTIFICER_BACKEND` when set.
        #[arg(long, value_name = "cpu|cuda|vulkan|auto")]
        backend: Option<String>,
        /// Allow MoE models whose family is still experimental (prints a one-line warning).
        /// Without it they are refused. CUDA refuses MoE either way.
        #[arg(long)]
        experimental_moe: bool,
    },
    /// Download a GGUF file from a Hugging Face repository into the local model store.
    ///
    /// Forms: `artificer pull <org>/<repo> <file.gguf>` or `artificer pull <org>/<repo>:<file.gguf>`.
    /// The download is checked against the repository's SHA-256 and resumed if interrupted.
    Pull {
        /// `<org>/<repo>` or `<org>/<repo>:<file.gguf>`.
        #[arg(value_name = "ORG/REPO[:FILE]")]
        target: String,
        /// File in the repository, when the first argument is `<org>/<repo>`.
        #[arg(value_name = "FILE")]
        file: Option<String>,
        /// Companion vision projector file in the same repository (`<file.gguf>` or
        /// `<org>/<repo>:<file.gguf>`).
        #[arg(long, value_name = "FILE")]
        mmproj: Option<String>,
        /// Repository revision (branch, tag or commit).
        #[arg(long, value_name = "REV", default_value = "main")]
        revision: String,
        /// Expected SHA-256 of the model file (64 hex digits). Must match the repository.
        #[arg(long, value_name = "HEX")]
        sha256: Option<String>,
    },

    /// List models in the local model store.
    Ls,

    /// Remove a pulled model from the local model store.
    Rm {
        /// `<org>/<repo>:<file.gguf>`, or a file name or `<org>/<repo>` that matches one entry.
        #[arg(value_name = "REF")]
        reference: String,
    },

    /// Perplexity over a text file, matching llama.cpp `llama-perplexity` (default mode at
    /// 8642541b): whole-file tokenization, `-c` chunks with BOS replacing each chunk's first
    /// token, second half of each chunk scored. Prints `[k]ppl,` per chunk and
    /// `Final estimate: PPL = X +/- Y`.
    Perplexity {
        model: PathBuf,
        /// Text file to evaluate (one trailing newline is dropped, as llama.cpp `-f` does).
        #[arg(short = 'f', long = "file")]
        file: PathBuf,
        /// Chunk / context length (llama.cpp `-c`).
        #[arg(short = 'c', long = "ctx", default_value_t = 512)]
        ctx: u32,
        /// Evaluate at most this many chunks (default: all whole chunks).
        #[arg(long)]
        chunks: Option<usize>,
        /// Matmul worker threads (sets `ARTIFICER_POOL`; default: available cores, max 16).
        #[arg(short = 't', long)]
        threads: Option<usize>,
        /// Store KV cache in f16 (default f32).
        #[arg(long)]
        kv_f16: bool,
        /// Compute backend: `cpu` (default), `cuda` (needs `--features cuda`), `vulkan` (experimental
        /// Vulkan compute backend, Phase 1; needs `--features vulkan`), or `auto` (Vulkan when
        /// available, otherwise CPU).
        #[arg(long, value_name = "cpu|cuda|vulkan|auto")]
        backend: Option<String>,
        /// Debug: write the file's token ids (one per line) here.
        #[arg(long)]
        dump_tokens: Option<PathBuf>,
        /// Allow MoE models whose family is still experimental (prints a one-line warning).
        /// Without it they are refused. CUDA refuses MoE either way.
        #[arg(long)]
        experimental_moe: bool,
    },
}

fn main() -> ExitCode {
    // Always log to stderr so stdout stays free for MCP stdio JSON-RPC.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect {
            model,
            metadata,
            tensors,
            no_mmap,
        } => inspect(model, metadata, tensors, no_mmap),
        Commands::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            stop,
            raw,
            hide_thinking,
            ctx,
            no_auto_ctx,
            kv_f16,
            backend,
            no_mmap: _,
            experimental_moe,
            image,
            vision,
        } => {
            // Image flags are checked and the files read before the model is touched.
            let model = artificer_cli::model_store::resolve_arg(model)?;
            let vision = resolve_mmproj(vision)?;
            let images = RunImages::prepare(image, vision, raw)?;
            cmd_run(
                model,
                prompt,
                max_tokens,
                temperature,
                top_p,
                top_k,
                seed,
                stop,
                raw,
                hide_thinking,
                load_opts(
                    ctx,
                    no_auto_ctx,
                    kv_f16,
                    backend.as_deref(),
                    false,
                    experimental_moe,
                )?,
                images,
            )
        }
        Commands::Bench {
            model,
            prompt,
            max_tokens,
            ctx,
            no_auto_ctx,
            kv_f16,
            backend,
            runs,
            warmup,
            experimental_moe,
        } => cmd_bench(
            model,
            prompt,
            max_tokens,
            load_opts(
                ctx,
                no_auto_ctx,
                kv_f16,
                backend.as_deref(),
                false,
                experimental_moe,
            )?,
            runs,
            warmup,
        ),
        Commands::Serve {
            model,
            host,
            security,
            overflow,
            vision,
            port,
            model_id,
            ctx,
            no_auto_ctx,
            kv_f16,
            backend,
            cpu_fallback,
            experimental_moe,
        } => cmd_serve_with_opts(
            artificer_cli::model_store::resolve_arg(model)?,
            host,
            port,
            model_id,
            load_opts(
                ctx,
                no_auto_ctx,
                kv_f16,
                backend.as_deref(),
                cpu_fallback || env_cpu_fallback(),
                experimental_moe,
            )?,
            security,
            overflow,
            resolve_mmproj(vision)?,
        ),
        Commands::Mcp {
            model,
            model_id,
            overflow,
            ctx,
            no_auto_ctx,
            kv_f16,
            backend,
            experimental_moe,
        } => cmd_mcp(
            model,
            model_id,
            load_opts(
                ctx,
                no_auto_ctx,
                kv_f16,
                backend.as_deref(),
                false,
                experimental_moe,
            )?,
            overflow,
        ),
        Commands::Pull {
            target,
            file,
            mmproj,
            revision,
            sha256,
        } => cmd_pull(target, file, mmproj, revision, sha256),
        Commands::Ls => {
            let store = artificer_cli::model_store::store_dir()?;
            let mut out = std::io::stdout().lock();
            artificer_cli::model_store::list(&store, &mut out)
        }
        Commands::Rm { reference } => {
            let store = artificer_cli::model_store::store_dir()?;
            let mut out = std::io::stdout().lock();
            artificer_cli::model_store::remove(&store, &reference, &mut out)
        }
        Commands::Perplexity {
            model,
            file,
            ctx,
            chunks,
            threads,
            kv_f16,
            backend,
            dump_tokens,
            experimental_moe,
        } => cmd_perplexity(
            model,
            file,
            ctx,
            chunks,
            threads,
            kv_f16,
            backend.as_deref(),
            dump_tokens,
            experimental_moe,
        ),
    }
}

fn load_opts(
    ctx: u32,
    no_auto_ctx: bool,
    kv_f16: bool,
    backend_flag: Option<&str>,
    cpu_fallback: bool,
    experimental_moe: bool,
) -> Result<EngineLoadOptions> {
    let backend = resolve_backend_kind(backend_flag)?;
    if backend == BackendKind::Cuda && !cuda_feature_enabled() && !cpu_fallback {
        anyhow::bail!(
            "CUDA backend requested but this binary was built without `--features cuda`; rebuild with `cargo build -p artificer-cli --release --features cuda` or use `--backend cpu`"
        );
    }
    if backend == BackendKind::Vulkan && !vulkan_feature_enabled() {
        anyhow::bail!(
            "Vulkan backend requested but this binary was built without `--features vulkan`; rebuild with `cargo build -p artificer-cli --release --features vulkan` or use `--backend cpu`"
        );
    }
    Ok(EngineLoadOptions {
        auto_context: !no_auto_ctx,
        max_context: ctx,
        kv_f16,
        kv_budget_bytes: None,
        backend,
        cpu_fallback,
        experimental_moe,
    })
}

fn env_cpu_fallback() -> bool {
    std::env::var("ARTIFICER_CPU_FALLBACK").is_ok_and(|v| v == "1")
}

fn log_load_banner(engine: &Engine, load_s: f32) {
    let mem = SystemMemory::detect();
    eprintln!(
        "loaded in {:.2}s  (backend={}, arch={}, {} layers, embd={}, vocab={}, n_ctx={}, avx2={}, avx512_vnni={}, pool={})",
        load_s,
        engine.backend_name(),
        engine.model().config.arch_str,
        engine.model().config.n_layer,
        engine.model().config.n_embd,
        engine.model().config.n_vocab,
        engine.model().config.n_ctx,
        avx2_enabled(),
        avx512_vnni_enabled(),
        pool_workers(),
    );
    if let Some(w) = engine.moe_warning() {
        eprintln!("warning: {w}");
    }
    if let Some(r) = engine.context_report {
        if r.capped {
            eprintln!("{}", context_capped_line(&r));
        }
    }
    if let Some(line) = host_ram_line(&mem, engine.kv_storage_bytes() as u64) {
        eprintln!("{line}");
    }
}

/// `host RAM: …`, or `None` when total RAM is unknown. Available RAM of 0 means not detected
/// (macOS reads only the total): print "unknown", never a made-up 0.0 GiB.
fn host_ram_line(mem: &SystemMemory, kv_storage_bytes: u64) -> Option<String> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if mem.total_bytes == 0 {
        return None;
    }
    let available = if mem.available_bytes > 0 {
        format!("{:.1} GiB", mem.available_bytes as f64 / GIB)
    } else {
        "unknown".to_string()
    };
    Some(format!(
        "host RAM: total {:.1} GiB, available {available}; KV storage {:.1} MiB",
        mem.total_bytes as f64 / GIB,
        kv_storage_bytes as f64 / (1024.0 * 1024.0),
    ))
}

/// `context capped: …`. RAM not detected leaves the budget at `u64::MAX`: say so instead of
/// printing it as MiB.
fn context_capped_line(r: &artificer_core::ContextBudgetReport) -> String {
    let budget = if r.budget_bytes == u64::MAX {
        "budget unknown: RAM not detected, capped by --ctx".to_string()
    } else {
        format!(
            "budget {:.1} MiB",
            r.budget_bytes as f64 / (1024.0 * 1024.0)
        )
    };
    format!(
        "context capped: GGUF asked for {} → effective {} (KV ~{:.1} MiB, {budget})",
        r.requested_ctx,
        r.effective_ctx,
        r.kv_bytes as f64 / (1024.0 * 1024.0),
    )
}

fn inspect(path: PathBuf, show_meta: bool, show_tensors: bool, no_mmap: bool) -> Result<()> {
    let opts = LoadOptions {
        mode: if no_mmap {
            LoadMode::Buffered
        } else {
            LoadMode::Mmap
        },
        validate_tensor_bounds: true,
    };

    let model = GgufModel::load_with(&path, opts)
        .with_context(|| format!("failed to load GGUF model `{}`", path.display()))?;

    print!("{}", model.summary());

    if show_meta {
        println!("\nMetadata:");
        for (k, v) in model.metadata().iter() {
            println!("  {k} = {v}");
        }
    }

    if show_tensors {
        println!("\nTensors ({}):", model.tensor_count());
        for t in model.tensors() {
            let nbytes = t
                .nbytes()
                .map(|n| format!("{n}"))
                .unwrap_or_else(|| "?".into());
            let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
            println!(
                "  {:40}  {:>8}  [{:>}]  {} bytes  (data+{})",
                t.name,
                t.tensor_type,
                shape.join(", "),
                nbytes,
                t.offset
            );
        }
    }

    Ok(())
}

/// Context for every model-load failure (`run`, `bench`, `perplexity`), so refusals read the same.
fn load_failed(path: &std::path::Path) -> String {
    format!("failed to load model `{}`", path.display())
}

/// `run --max-tokens` held to half the context, as the server's reply cap;
/// a note on stderr says so when it is.
fn run_max_tokens(max_tokens: usize, n_ctx: usize) -> usize {
    let cap = (n_ctx / 2).max(1);
    if max_tokens > cap {
        eprintln!(
            "--max-tokens {max_tokens} is over half the context; using {cap} (n_ctx={n_ctx})"
        );
        cap
    } else {
        max_tokens
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_run(
    path: PathBuf,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: i32,
    seed: Option<u64>,
    stop: Vec<String>,
    raw: bool,
    hide_thinking: bool,
    opts: EngineLoadOptions,
    images: Option<RunImages>,
) -> Result<()> {
    eprintln!("loading {} ...", path.display());
    let t0 = Instant::now();
    let mut engine = Engine::load_with(&path, opts).with_context(|| load_failed(&path))?;
    log_load_banner(&engine, t0.elapsed().as_secs_f32());
    let max_tokens = run_max_tokens(max_tokens, engine.model().config.n_ctx as usize);
    if let Some(images) = images {
        return run_with_images(
            &mut engine,
            &prompt,
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            stop,
            hide_thinking,
            images,
        );
    }

    // `--raw`: the caller supplies the whole template, so its control tokens are parsed.
    // Otherwise the prompt is user text and can never become a special token.
    let formatted = if raw {
        RenderedPrompt::raw(&prompt)
    } else {
        render_user_chat_prompt(&engine.model().tokenizer, &prompt)
            .context("chat template formatting failed")?
    };
    let template_src = formatted.source();

    let mut stop_strings = stop;
    if stop_strings.is_empty() && !raw {
        stop_strings.extend(["\nUSER:".into(), "\nUser:".into(), "\nASSISTANT:".into()]);
    }
    // Always include ChatML controls; runtime also merges these, but listing them
    // here keeps CLI `--stop` behavior obvious for raw Nemotron-style prompts.
    for s in artificer_runtime::CHAT_CONTROL_STOP_STRINGS {
        if !stop_strings.iter().any(|x| x == *s) {
            stop_strings.push((*s).to_owned());
        }
    }

    let cfg = GenerateConfig {
        max_tokens,
        temperature,
        top_p,
        top_k,
        stop_on_eos: true,
        seed,
        stop_token_ids: Vec::new(),
        stop_strings,
    };

    eprintln!("user: {prompt:?}");
    match formatted.template_error() {
        // Loud: the model is not getting its own chat format.
        Some(e) => {
            eprintln!("template: {template_src:?} (WARNING: GGUF chat_template failed: {e})")
        }
        None => eprintln!("template: {template_src:?}"),
    }
    let implicit_open = formatted
        .encode(&engine.model().tokenizer, true)
        .map(|ids| {
            artificer_runtime::ThinkTracker::new(&engine.model().tokenizer, &ids).starts_inside()
        })
        .unwrap_or(false);
    let mut stream = RunStreamer::new(
        std::io::stdout(),
        cfg.stop_strings.clone(),
        hide_thinking,
        implicit_open,
    );
    let mut stream_err = None;
    let t1 = Instant::now();
    let out = engine
        .generate_prompt_with_callback(&formatted, &cfg, |ev| {
            let StreamEvent::Token { text, .. } = ev;
            if stream_err.is_none() {
                if let Err(e) = stream.push(&text) {
                    stream_err = Some(e);
                }
            }
        })
        .context("generation failed")?;
    let elapsed = t1.elapsed().as_secs_f32();
    let n_new = out.completion_tokens.len();
    let tps = if elapsed > 0.0 {
        n_new as f32 / elapsed
    } else {
        0.0
    };

    eprintln!(
        "generated {n_new} tokens in {elapsed:.2}s ({tps:.2} tok/s); prompt tokens={}; finish={:?}",
        out.prompt_tokens.len(),
        out.finish_reason
    );
    finish_stream(&mut stream, stream_err, &out)
}

/// Write the rest of the streamed reply (and its newline). A closed stdout is not an
/// error; any other stdout failure is reported.
fn finish_stream(
    stream: &mut RunStreamer<std::io::Stdout>,
    stream_err: Option<std::io::Error>,
    out: &artificer_runtime::GenerateOutput,
) -> Result<()> {
    if let Some(e) = stream_err {
        return Err(e).context("writing to stdout failed");
    }
    let body = run_stdout_body(
        &out.text,
        stream.hide_thinking(),
        out.prompt_opens_think,
        out.finish_reason,
    );
    stream.finish(&body).context("writing to stdout failed")?;
    Ok(())
}

/// Body printed to stdout by `run` (no trailing newline). With `--hide-thinking` off
/// this is `text.trim()`, the same as before the flag existed.
fn run_stdout_body(text: &str, hide: bool, implicit_open: bool, finish: FinishReason) -> String {
    let body = if hide {
        hide_thinking(text, implicit_open, finish)
    } else {
        text.to_owned()
    };
    body.trim().to_owned()
}

fn cmd_bench(
    path: PathBuf,
    prompt: String,
    max_tokens: usize,
    opts: EngineLoadOptions,
    runs: u32,
    warmup: u32,
) -> Result<()> {
    eprintln!("loading {} ...", path.display());
    let t0 = Instant::now();
    let mut engine = Engine::load_with(&path, opts).with_context(|| load_failed(&path))?;
    log_load_banner(&engine, t0.elapsed().as_secs_f32());

    let formatted = render_user_chat_prompt(&engine.model().tokenizer, &prompt)
        .context("chat template formatting failed")?;
    let cfg = GenerateConfig {
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        stop_on_eos: true,
        seed: Some(1),
        stop_token_ids: Vec::new(),
        stop_strings: vec!["\nUSER:".into(), "\nUser:".into(), "\nASSISTANT:".into()],
    };

    // Warm-up generates (not timed), same process / same engine as the timed runs.
    for _ in 0..warmup {
        let _ = engine
            .generate_prompt(&formatted, &cfg)
            .context("warmup failed")?;
    }
    if profile_env_enabled() {
        profile_reset();
    }

    let mut total_prompt = 0usize;
    let mut total_gen = 0usize;
    let mut total_s = 0.0f32;
    let mut total_decode_s = 0.0f32;
    for i in 0..runs.max(1) {
        let t1 = Instant::now();
        let mut first = true;
        let mut t_first = Instant::now();
        let out = engine
            .generate_prompt_with_callback(&formatted, &cfg, |_| {
                if first {
                    t_first = Instant::now();
                    first = false;
                }
            })
            .with_context(|| format!("bench run {i} failed"))?;
        let elapsed = t1.elapsed().as_secs_f32();
        let decode_s = if out.completion_tokens.is_empty() {
            0.0
        } else {
            t_first.elapsed().as_secs_f32()
        };
        total_prompt += out.prompt_tokens.len();
        total_gen += out.completion_tokens.len();
        total_s += elapsed;
        total_decode_s += decode_s;
        let e2e = if elapsed > 0.0 {
            out.completion_tokens.len() as f32 / elapsed
        } else {
            0.0
        };
        let dec = if decode_s > 0.0 {
            out.completion_tokens.len() as f32 / decode_s
        } else {
            0.0
        };
        let t = out.timings;
        eprintln!(
            "run {}: prompt={} gen={} wall={:.3}s (e2e {:.2} gen-tok/s) decode≈{:.3}s ({:.2} tok/s) engine_prefill={:.3}ms ({:.2} tok/s) engine_decode={:.3}ms ({:.2} tok/s)",
            i + 1,
            out.prompt_tokens.len(),
            out.completion_tokens.len(),
            elapsed,
            e2e,
            decode_s,
            dec,
            t.prefill_ms,
            t.prefill_tok_s().unwrap_or(0.0),
            t.decode_ms,
            t.decode_tok_s().unwrap_or(0.0)
        );
    }
    let avg_e2e = if total_s > 0.0 {
        total_gen as f32 / total_s
    } else {
        0.0
    };
    let avg_dec = if total_decode_s > 0.0 {
        total_gen as f32 / total_decode_s
    } else {
        0.0
    };
    eprintln!("--- bench summary ---");
    eprintln!("avg e2e gen-tok/s (includes prefill): {avg_e2e:.2}");
    eprintln!("avg decode tok/s (after first token): {avg_dec:.2}");
    eprintln!(
        "total prompt tokens: {total_prompt}, total gen tokens: {total_gen}, wall: {total_s:.3}s"
    );
    if let Some(rss) = peak_rss_bytes() {
        eprintln!(
            "peak RSS (VmHWM): {:.1} MiB",
            rss as f64 / (1024.0 * 1024.0)
        );
    }
    if let Some(rss) = current_rss_bytes() {
        eprintln!("current RSS: {:.1} MiB", rss as f64 / (1024.0 * 1024.0));
    }
    eprintln!(
        "avx2: {}  avx512: {}  avx512_vnni: {}  pool: {}",
        avx2_enabled(),
        avx512_enabled(),
        avx512_vnni_enabled(),
        pool_workers()
    );
    if profile_env_enabled() {
        profile_dump("bench-decode");
    }
    Ok(())
}

/// CLI security settings for `serve`. Environment is read only here, not by library callers
/// (so embedded servers and tests keep their explicit defaults).
///
/// `api_key` is a raw `String` so clap does not parse it through [`artificer_server::ApiKey`]'s
/// `FromStr` (that error path echoes the value). Validation happens in [`ServeSecurityArgs::apply`].
#[derive(clap::Args, Default)]
struct ServeSecurityArgs {
    /// Extra Host names (comma-separated), added to loopback defaults. `*` disables the
    /// Host check. Also ARTIFICER_ALLOWED_HOSTS.
    #[arg(long, value_name = "HOSTS")]
    allowed_hosts: Option<String>,
    /// Extra Origin values (comma-separated), added to loopback defaults. `*` disables
    /// the Origin check. Also ARTIFICER_ALLOWED_ORIGINS.
    #[arg(long, value_name = "ORIGINS")]
    allowed_origins: Option<String>,
    /// Require Authorization: Bearer on every route except GET /health. Also ARTIFICER_API_KEY.
    /// A key may start with one `-` (`--api-key -abc`); a value starting with `--` is refused,
    /// since it is almost always a missing key followed by the next option.
    #[arg(long, value_name = "KEY", allow_hyphen_values = true)]
    api_key: Option<String>,
    /// Allow a non-loopback --host without an API key (unsafe on an untrusted network).
    #[arg(long)]
    allow_insecure_bind: bool,
}

impl std::fmt::Debug for ServeSecurityArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServeSecurityArgs")
            .field("allowed_hosts", &self.allowed_hosts)
            .field("allowed_origins", &self.allowed_origins)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("allow_insecure_bind", &self.allow_insecure_bind)
            .finish()
    }
}

impl ServeSecurityArgs {
    fn apply(self, cfg: &mut ServerConfig) -> Result<()> {
        let env = |name: &str| -> Result<Option<String>> {
            match std::env::var(name) {
                Ok(v) => Ok(Some(v)),
                Err(std::env::VarError::NotPresent) => Ok(None),
                Err(std::env::VarError::NotUnicode(_)) => {
                    Err(anyhow::anyhow!("{name} must be valid UTF-8"))
                }
            }
        };
        let list = |v: Option<String>| -> Vec<String> {
            v.unwrap_or_default()
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        };
        cfg.allowed_hosts = list(match self.allowed_hosts {
            Some(v) => Some(v),
            None => env("ARTIFICER_ALLOWED_HOSTS")?,
        });
        cfg.allowed_origins = list(match self.allowed_origins {
            Some(v) => Some(v),
            None => env("ARTIFICER_ALLOWED_ORIGINS")?,
        });
        cfg.api_key =
            match self.api_key {
                Some(v) if v.starts_with("--") => {
                    // Never echo the value: it may be a real key.
                    return Err(anyhow::anyhow!(
                        "--api-key must be followed by the key; a value starting with \"--\" is \
                         refused (use ARTIFICER_API_KEY for such a key)"
                    ));
                }
                Some(v) => Some(v.parse::<artificer_server::ApiKey>().map_err(|e| {
                    anyhow::anyhow!("{}", e.replacen("the API key", "--api-key", 1))
                })?),
                None => match env("ARTIFICER_API_KEY")? {
                    None => None,
                    Some(v) => Some(v.parse::<artificer_server::ApiKey>().map_err(|e| {
                        anyhow::anyhow!("{}", e.replacen("the API key", "ARTIFICER_API_KEY", 1))
                    })?),
                },
            };
        cfg.allow_insecure_bind = self.allow_insecure_bind;
        Ok(())
    }
}

// Keep the no-extra-options entry point for the existing bind-first CLI tests.
#[cfg(test)]
fn cmd_serve(
    path: PathBuf,
    host: String,
    port: u16,
    model_id: Option<String>,
    opts: EngineLoadOptions,
) -> Result<()> {
    cmd_serve_with_security(
        path,
        host,
        port,
        model_id,
        opts,
        ServeSecurityArgs::default(),
    )
}

// Keep the security-only entry point for the existing CLI tests.
#[cfg(test)]
fn cmd_serve_with_security(
    path: PathBuf,
    host: String,
    port: u16,
    model_id: Option<String>,
    opts: EngineLoadOptions,
    security: ServeSecurityArgs,
) -> Result<()> {
    cmd_serve_with_opts(
        path,
        host,
        port,
        model_id,
        opts,
        security,
        ServeOverflowArgs::default(),
        ServeVisionArgs::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn cmd_serve_with_opts(
    path: PathBuf,
    host: String,
    port: u16,
    model_id: Option<String>,
    opts: EngineLoadOptions,
    security: ServeSecurityArgs,
    overflow: ServeOverflowArgs,
    vision: ServeVisionArgs,
) -> Result<()> {
    let model_id = model_id.unwrap_or_else(|| default_model_id(&path));
    let mut cfg = ServerConfig {
        host,
        port,
        model_path: path,
        model_id,
        ..ServerConfig::default()
    };
    security.apply(&mut cfg)?;
    overflow.apply(&mut cfg);
    vision.apply(&mut cfg)?;
    // Stash load opts via environment-less path: ServerConfig extension.
    cfg.load_opts = Some(opts);
    match serve_blocking(cfg) {
        // Already one plain line (address, OS error, what to try): print it without a chain.
        Err(e @ ServerError::Bind { .. }) => Err(anyhow::anyhow!("{e}")),
        other => other.context("server failed"),
    }
}

fn cmd_mcp(
    path: PathBuf,
    model_id: Option<String>,
    opts: EngineLoadOptions,
    overflow: McpOverflowArgs,
) -> Result<()> {
    let model_id = model_id.unwrap_or_else(|| default_model_id(&path));
    let mcp = McpOptions {
        overflow: overflow.overflow.map(OverflowMode::from),
        max_reply_tokens: overflow.max_reply_tokens,
    };
    serve_mcp_stdio_blocking_with(&path, model_id, opts, mcp).context("MCP server failed")
}

/// `--overflow` values (clap rejects anything else and lists these).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum OverflowArg {
    Compress,
    Drop,
    Error,
}

impl From<OverflowArg> for OverflowMode {
    fn from(a: OverflowArg) -> Self {
        match a {
            OverflowArg::Compress => OverflowMode::Compress,
            OverflowArg::Drop => OverflowMode::Drop,
            OverflowArg::Error => OverflowMode::Error,
        }
    }
}

/// `serve` overflow and reply-cap flags (0.1.2). Each is checked against the loaded
/// model's context at startup; a bad value stops the server with one line.
#[derive(clap::Args, Debug, Default)]
struct ServeOverflowArgs {
    /// What to do when a chat gets close to filling the context:
    /// compress (summarize older turns; needs a context of at least
    /// 4,096 tokens), drop (remove the oldest turns), or error (refuse
    /// the request with context_length_exceeded).
    /// Without this flag: compress on CUDA, drop on CPU (the backend
    /// actually in use). A request's own "overflow" field overrides it.
    #[arg(long, value_enum, value_name = "MODE")]
    overflow: Option<OverflowArg>,
    /// Largest reply in tokens, thinking included: 16 up to half the context.
    /// Without this flag: half the context. A request's max_tokens is held to it.
    #[arg(long, value_name = "N")]
    max_reply_tokens: Option<usize>,
    /// The overflow trigger as a share of the context, 0.50 to 0.90 (default 0.80).
    /// For compress it must also be at least the summary target plus 0.35 plus 256
    /// tokens' share of the context (about 0.62 at 4,096 tokens with the default target).
    /// A request's "compress_at" field overrides it.
    #[arg(long, value_name = "SHARE")]
    compress_at: Option<f64>,
    /// The summary's ceiling as a share of the context, 0.05 to 0.30 (default 0.20).
    /// A request's "summary_target" field overrides it.
    #[arg(long, value_name = "SHARE")]
    summary_target: Option<f64>,
    /// Let a model under 1B parameters compress. Small models summarize their own history
    /// unreliably, so by default they drop and compress is refused (a 400 for a request,
    /// an error for --overflow compress). ARTIFICER_ALLOW_SMALL_MODEL_COMPRESS=1 does the
    /// same (and is how `mcp` takes it).
    #[arg(long)]
    allow_small_model_compress: bool,
}

impl ServeOverflowArgs {
    fn apply(self, cfg: &mut ServerConfig) {
        cfg.overflow_default = self.overflow.map(OverflowMode::from);
        cfg.max_reply_tokens = self.max_reply_tokens;
        cfg.compress_at = self.compress_at;
        cfg.summary_target = self.summary_target;
        cfg.allow_small_model_compress = self.allow_small_model_compress;
    }
}

/// `serve` vision flags (0.2.0). Every limit defaults to the 0.2.0 decision; a value
/// out of range stops the server with one line naming the flag.
#[derive(clap::Args, Debug, Default)]
struct ServeVisionArgs {
    /// Vision projector GGUF (mmproj) for the model: turns on image input (serve:
    /// image_url parts with base64 data: URLs in /v1/chat/completions; run: --image files),
    /// PNG or JPEG. Only this file is used; a projector next to the model is never picked up
    /// on its own. CPU only.
    #[arg(long, value_name = "PATH")]
    mmproj: Option<PathBuf>,
    /// Most bytes per image after base64 decoding (default 8388608, 8 MiB).
    #[arg(long, value_name = "BYTES")]
    image_max_bytes: Option<usize>,
    /// Most pixels per image side (default 8192).
    #[arg(long, value_name = "PX")]
    image_max_side: Option<u32>,
    /// Most pixels per image (default 33554432, 32 MP).
    #[arg(long, value_name = "PX")]
    image_max_pixels: Option<u64>,
    /// Most images per request (default 4).
    #[arg(long, value_name = "N")]
    image_max_count: Option<usize>,
    /// Most decoded RGB bytes over all images of one request (default 402653184, 384 MiB).
    #[arg(long, value_name = "BYTES")]
    image_max_request_decoded_bytes: Option<u64>,
    /// Most image slices per image; the overview tile is extra (default 16).
    #[arg(long, value_name = "N")]
    image_max_tiles: Option<u32>,
    /// Encoder activation memory allowed per image (default 536870912, 512 MiB).
    #[arg(long, value_name = "BYTES")]
    image_activation_budget_bytes: Option<u64>,
    /// Seconds allowed for reading all images of one request (default 120).
    #[arg(long, value_name = "SECS")]
    image_encode_timeout: Option<u64>,
}

impl ServeVisionArgs {
    fn apply(self, cfg: &mut ServerConfig) -> Result<()> {
        let limits = self.limits()?;
        cfg.mmproj_path = self.mmproj;
        cfg.vision_limits = limits;
        Ok(())
    }

    /// The image limits these flags set (defaults for the rest), checked; the `--image-*`
    /// flags need `--mmproj`.
    fn limits(&self) -> Result<VisionLimits> {
        let d = VisionLimits::default();
        let any_limit = self.image_max_bytes.is_some()
            || self.image_max_side.is_some()
            || self.image_max_pixels.is_some()
            || self.image_max_count.is_some()
            || self.image_max_request_decoded_bytes.is_some()
            || self.image_max_tiles.is_some()
            || self.image_activation_budget_bytes.is_some()
            || self.image_encode_timeout.is_some();
        if any_limit && self.mmproj.is_none() {
            anyhow::bail!("the --image-* flags need --mmproj");
        }
        let limits = VisionLimits {
            max_image_bytes: self.image_max_bytes.unwrap_or(d.max_image_bytes),
            max_side: self.image_max_side.unwrap_or(d.max_side),
            max_pixels: self.image_max_pixels.unwrap_or(d.max_pixels),
            max_images: self.image_max_count.unwrap_or(d.max_images),
            max_request_decoded_bytes: self
                .image_max_request_decoded_bytes
                .unwrap_or(d.max_request_decoded_bytes),
            max_tiles: self.image_max_tiles.unwrap_or(d.max_tiles),
            activation_budget_bytes: self
                .image_activation_budget_bytes
                .unwrap_or(d.activation_budget_bytes),
            encode_timeout: self
                .image_encode_timeout
                .map_or(d.encode_timeout, std::time::Duration::from_secs),
        };
        limits.validate().map_err(|e| anyhow::anyhow!(e))?;
        Ok(limits)
    }
}

/// `run --image` (0.2.0): the projector, the limits and the image files, read before the
/// model is loaded. Reading a file the user named on the command line is the user's own act;
/// only its size is checked here (from metadata, then while reading, so a growing or huge file
/// is never read whole). Everything else is the server's image intake.
struct RunImages {
    mmproj: PathBuf,
    limits: VisionLimits,
    files: Vec<Vec<u8>>,
}

impl RunImages {
    /// `None` for a text-only run. Errors name images by position and file name, never by
    /// directory, and never echo file contents.
    fn prepare(paths: Vec<PathBuf>, vision: ServeVisionArgs, raw: bool) -> Result<Option<Self>> {
        let limits = vision.limits()?;
        let Some(mmproj) = vision.mmproj else {
            if paths.is_empty() {
                return Ok(None);
            }
            anyhow::bail!(
                "--image needs --mmproj PATH, the vision projector GGUF for this model \
                 (a projector is never picked up on its own); without one the model does not accept images"
            );
        };
        if paths.is_empty() {
            anyhow::bail!("--mmproj on run is only used with --image");
        }
        if raw {
            anyhow::bail!("--raw cannot be combined with --image (images need the chat template)");
        }
        if paths.len() > limits.max_images {
            anyhow::bail!(
                "{} --image files given; the limit is {} (--image-max-count)",
                paths.len(),
                limits.max_images
            );
        }
        let files = paths
            .iter()
            .enumerate()
            .map(|(k, p)| read_image_file(k, p, limits.max_image_bytes))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self {
            mmproj,
            limits,
            files,
        }))
    }
}

/// `--image N (name.png)`: the 1-based position and the file name only.
fn image_label(index: usize, path: &std::path::Path) -> String {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if name.is_empty() {
        format!("--image {}", index + 1)
    } else {
        format!("--image {} ({name})", index + 1)
    }
}

/// One line for an I/O failure: its kind only (an OS message may quote the path).
fn io_kind_text(e: &std::io::Error) -> &'static str {
    match e.kind() {
        std::io::ErrorKind::NotFound => "file not found",
        std::io::ErrorKind::PermissionDenied => "permission denied",
        _ => "the file could not be read",
    }
}

fn read_image_file(index: usize, path: &std::path::Path, max_bytes: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let label = image_label(index, path);
    let meta =
        std::fs::metadata(path).map_err(|e| anyhow::anyhow!("{label}: {}", io_kind_text(&e)))?;
    if !meta.is_file() {
        anyhow::bail!("{label}: not a file");
    }
    let over = |n: u64| {
        anyhow::anyhow!(
            "{label}: {n} bytes is over the limit of {max_bytes} bytes (--image-max-bytes)"
        )
    };
    if meta.len() > max_bytes as u64 {
        return Err(over(meta.len()));
    }
    let file =
        std::fs::File::open(path).map_err(|e| anyhow::anyhow!("{label}: {}", io_kind_text(&e)))?;
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(max_bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| anyhow::anyhow!("{label}: {}", io_kind_text(&e)))?;
    if bytes.len() > max_bytes {
        return Err(over(bytes.len() as u64));
    }
    if bytes.is_empty() {
        anyhow::bail!("{label}: the file is empty");
    }
    Ok(bytes)
}

/// `run` with images: the same reply settings and stdout as a text run; the prompt goes
/// through the server's one-shot image path (the same checks as `serve`).
#[allow(clippy::too_many_arguments)]
fn run_with_images(
    engine: &mut Engine,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: i32,
    seed: Option<u64>,
    stop: Vec<String>,
    hide_thinking: bool,
    images: RunImages,
) -> Result<()> {
    let mut stop_strings = stop;
    if stop_strings.is_empty() {
        stop_strings.extend(["\nUSER:".into(), "\nUser:".into(), "\nASSISTANT:".into()]);
    }
    for s in artificer_runtime::CHAT_CONTROL_STOP_STRINGS {
        if !stop_strings.iter().any(|x| x == *s) {
            stop_strings.push((*s).to_owned());
        }
    }
    let cfg = GenerateConfig {
        max_tokens,
        temperature,
        top_p,
        top_k,
        stop_on_eos: true,
        seed,
        stop_token_ids: Vec::new(),
        stop_strings,
    };
    let count = images.files.len();
    // Sizes only: never the bytes, the base64 or a path.
    eprintln!(
        "user: {prompt:?} with {count} image{} ({} bytes)",
        if count == 1 { "" } else { "s" },
        images.files.iter().map(Vec::len).sum::<usize>()
    );
    let implicit_open = artificer_runtime::template_opens_think(&engine.model().tokenizer);
    let mut stream = RunStreamer::new(
        std::io::stdout(),
        cfg.stop_strings.clone(),
        hide_thinking,
        implicit_open,
    );
    let mut stream_err = None;
    let t1 = Instant::now();
    let out = generate_once_with_images(
        engine,
        &images.mmproj,
        images.limits,
        prompt,
        images.files,
        &cfg,
        |ev| {
            let StreamEvent::Token { text, .. } = ev;
            if stream_err.is_none() {
                if let Err(e) = stream.push(&text) {
                    stream_err = Some(e);
                }
            }
        },
        || false,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let elapsed = t1.elapsed().as_secs_f32();
    let n_new = out.completion_tokens.len();
    let tps = if elapsed > 0.0 {
        n_new as f32 / elapsed
    } else {
        0.0
    };
    eprintln!(
        "generated {n_new} tokens in {elapsed:.2}s ({tps:.2} tok/s, image reading included); prompt tokens={}; finish={:?}",
        out.prompt_tokens.len(),
        out.finish_reason
    );
    finish_stream(&mut stream, stream_err, &out)
}

/// `mcp` overflow and reply-cap flags (0.1.2), as on `serve`.
#[derive(clap::Args, Debug, Default)]
struct McpOverflowArgs {
    /// What to do when a chat gets close to filling the context:
    /// compress (summarize older turns; needs a context of at least
    /// 4,096 tokens), drop (remove the oldest turns), or error (refuse
    /// the request with context_length_exceeded).
    /// Without this flag: compress on CUDA, drop on CPU (the backend
    /// actually in use). A request's own "overflow" field overrides it.
    #[arg(long, value_enum, value_name = "MODE")]
    overflow: Option<OverflowArg>,
    /// Largest reply in tokens, thinking included: 16 up to half the context.
    /// Without this flag: half the context.
    #[arg(long, value_name = "N")]
    max_reply_tokens: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn cmd_perplexity(
    path: PathBuf,
    file: PathBuf,
    ctx: u32,
    chunks: Option<usize>,
    threads: Option<usize>,
    kv_f16: bool,
    backend_flag: Option<&str>,
    dump_tokens: Option<PathBuf>,
    experimental_moe: bool,
) -> Result<()> {
    use artificer_core::perplexity::{run_perplexity, PplPlan};
    use artificer_core::{create_backend, KvElem, LlamaModel};

    // The matmul pool is created lazily on first use, so this must run before any work.
    if let Some(t) = threads {
        anyhow::ensure!((1..=64).contains(&t), "--threads must be 1..=64");
        std::env::set_var("ARTIFICER_POOL", t.to_string());
    }
    let kind = resolve_backend_kind(backend_flag)?;
    if kind == BackendKind::Cuda && !cuda_feature_enabled() {
        anyhow::bail!("CUDA backend requested but this binary was built without `--features cuda`");
    }
    if kind == BackendKind::Vulkan && !vulkan_feature_enabled() {
        anyhow::bail!(
            "Vulkan backend requested but this binary was built without `--features vulkan`"
        );
    }

    let bytes = std::fs::read(&file).with_context(|| format!("read {}", file.display()))?;
    let mut text =
        String::from_utf8(bytes).with_context(|| format!("{} is not UTF-8", file.display()))?;
    // llama.cpp `-f` (common/arg.cpp): drop one trailing newline.
    if text.ends_with('\n') {
        text.pop();
    }

    eprintln!("loading {} ...", path.display());
    let t0 = Instant::now();
    let mut model = LlamaModel::load(&path).with_context(|| load_failed(&path))?;
    model.config.n_ctx = ctx;
    // Same order as `Engine`: the CUDA refusal (MoE included) wins over the MoE flag.
    // Both refusals carry the same "failed to load model" context as `run`.
    if kind == BackendKind::Cuda {
        model
            .check_cuda_supported()
            .with_context(|| load_failed(&path))?;
    }
    if let Some(w) = model
        .config
        .check_moe_gate(experimental_moe)
        .with_context(|| load_failed(&path))?
    {
        eprintln!("warning: {w}");
    }
    let be = create_backend(kind)?;
    eprintln!(
        "loaded in {:.2}s (backend={kind:?}, arch={}, vocab={}, pool={})",
        t0.elapsed().as_secs_f32(),
        model.config.arch_str,
        model.config.n_vocab,
        pool_workers()
    );

    // llama.cpp: common_tokenize(ctx, prompt, add_special = true, parse_special = false).
    let t1 = Instant::now();
    let tokens = model.tokenizer.encode_with(&text, true, false)?;
    eprintln!(
        "perplexity: tokenized {} bytes -> {} tokens in {:.1} ms (add_bos={}, bos_id={})",
        text.len(),
        tokens.len(),
        t1.elapsed().as_secs_f64() * 1e3,
        model.tokenizer.add_bos,
        model.tokenizer.bos_id
    );
    if let Some(p) = &dump_tokens {
        let s: String = tokens.iter().map(|t| format!("{t}\n")).collect();
        std::fs::write(p, s).with_context(|| format!("write {}", p.display()))?;
    }
    let plan = PplPlan::new(tokens.len(), ctx as usize, chunks)?;
    eprintln!(
        "perplexity: calculating perplexity over {} chunks, n_ctx={}, scored tokens {} ({} per chunk, positions {}..{})",
        plan.n_chunk,
        plan.n_ctx,
        plan.scored_total(),
        plan.scored_per_chunk(),
        plan.scored_positions().start,
        plan.scored_positions().end
    );
    let kv = if kv_f16 { KvElem::F16 } else { KvElem::F32 };
    let t2 = Instant::now();
    let mut out = std::io::stdout();
    let r = run_perplexity(&model, be.as_ref(), &tokens, &plan, kv, &mut out)?;
    let secs = t2.elapsed().as_secs_f64();
    match r.stderr {
        Some(se) => println!("Final estimate: PPL = {:.4} +/- {:.5}", r.ppl, se),
        None => println!(
            "Final estimate: PPL = {:.4} (non-positive variance; no stderr)",
            r.ppl
        ),
    }
    eprintln!(
        "perplexity: scored {} tokens in {secs:.2}s ({:.2} s/chunk)",
        r.accum.count,
        secs / plan.n_chunk.max(1) as f64
    );
    Ok(())
}

fn default_model_id(path: &std::path::Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "local-model".into())
}

#[cfg(test)]
mod tests {
    use super::{
        cmd_serve, context_capped_line, host_ram_line, load_failed, load_opts, Cli, Commands,
    };
    use anyhow::Context;
    use artificer_core::SystemMemory;
    use clap::Parser;

    fn report(budget_bytes: u64) -> artificer_core::ContextBudgetReport {
        artificer_core::ContextBudgetReport {
            requested_ctx: 32768,
            effective_ctx: 8192,
            budget_bytes,
            kv_bytes: 512 << 20,
            total_ram_bytes: 0,
            available_ram_bytes: 0,
            capped: true,
        }
    }

    #[test]
    fn host_ram_line_says_unknown_for_undetected_available_ram() {
        let mem = |total_bytes, available_bytes| SystemMemory {
            total_bytes,
            available_bytes,
        };
        // macOS: total only.
        assert_eq!(
            host_ram_line(&mem(16 << 30, 0), 64 << 20).as_deref(),
            Some("host RAM: total 16.0 GiB, available unknown; KV storage 64.0 MiB")
        );
        // Linux / Windows: both read.
        assert_eq!(
            host_ram_line(&mem(16 << 30, 6 << 30), 64 << 20).as_deref(),
            Some("host RAM: total 16.0 GiB, available 6.0 GiB; KV storage 64.0 MiB")
        );
        assert_eq!(host_ram_line(&mem(0, 0), 64 << 20), None);
    }

    #[test]
    fn unknown_ram_never_prints_the_u64_max_budget() {
        let line = context_capped_line(&report(u64::MAX));
        assert_eq!(
            line,
            "context capped: GGUF asked for 32768 → effective 8192 (KV ~512.0 MiB, budget unknown: RAM not detected, capped by --ctx)"
        );
        assert!(!line.contains("17592186044416"), "{line}");
        let known = context_capped_line(&report(3 << 30));
        assert!(known.ends_with("budget 3072.0 MiB)"), "{known}");
    }

    #[test]
    fn busy_port_is_one_plain_line_before_the_model_is_read() {
        let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = held.local_addr().unwrap().port();
        let e = cmd_serve(
            std::path::PathBuf::from("/nonexistent/artificer-cli-bind.gguf"),
            "127.0.0.1".into(),
            port,
            None,
            artificer_runtime::EngineLoadOptions::default(),
        )
        .unwrap_err();
        // What main prints: `error: {e:#}`.
        let line = format!("{e:#}");
        assert!(
            line.starts_with(&format!("could not listen on 127.0.0.1:{port} (")),
            "{line}"
        );
        assert!(line.ends_with("try --port <N>."), "{line}");
        assert!(line.contains("already in use"), "{line}");
        assert!(!line.contains("server failed"), "{line}");
        assert!(!line.contains("artificer-cli-bind"), "{line}");
        assert!(!line.contains('\n'), "{line}");
        drop(held);
    }

    #[test]
    fn free_port_and_missing_model_is_a_load_error_and_frees_the_port() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let e = cmd_serve(
            std::path::PathBuf::from("/nonexistent/artificer-cli-load.gguf"),
            "127.0.0.1".into(),
            port,
            None,
            artificer_runtime::EngineLoadOptions::default(),
        )
        .unwrap_err();
        let text = format!("{e:#}");
        assert!(text.starts_with("server failed: "), "{text}");
        assert!(!text.contains("could not listen"), "{text}");
        // The bound listener is dropped with the failed load: the port is free again.
        std::net::TcpListener::bind(("127.0.0.1", port))
            .unwrap_or_else(|err| panic!("port {port} still held after the load error: {err}"));
    }

    #[test]
    fn load_refusal_carries_failed_to_load_context() {
        let path = std::path::PathBuf::from("m.gguf");
        let gate = "`olmoe` is an MoE model; MoE support is experimental: pass --experimental-moe to load it";
        let r: Result<(), _> = Err(artificer_core::CoreError::Other(gate.into()));
        let e = r.with_context(|| load_failed(&path)).unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            format!("failed to load model `m.gguf`: {gate}")
        );
    }

    fn experimental_moe_of(args: &[&str]) -> bool {
        match Cli::try_parse_from(args.iter().copied()).unwrap().command {
            Commands::Run {
                experimental_moe, ..
            }
            | Commands::Bench {
                experimental_moe, ..
            }
            | Commands::Serve {
                experimental_moe, ..
            }
            | Commands::Mcp {
                experimental_moe, ..
            }
            | Commands::Perplexity {
                experimental_moe, ..
            } => experimental_moe,
            Commands::Inspect { .. } => panic!("inspect has no --experimental-moe"),
            Commands::Pull { .. } | Commands::Ls | Commands::Rm { .. } => {
                panic!("pull, ls and rm have no --experimental-moe")
            }
        }
    }

    #[test]
    fn experimental_moe_flag_parses_on_every_loading_command() {
        let cmds: [&[&str]; 5] = [
            &["artificer", "run", "m.gguf", "-p", "hi"],
            &["artificer", "bench", "m.gguf"],
            &["artificer", "serve", "m.gguf"],
            &["artificer", "mcp", "m.gguf"],
            &["artificer", "perplexity", "m.gguf", "-f", "t.txt"],
        ];
        for base in cmds {
            assert!(!experimental_moe_of(base), "{base:?} default");
            let mut with: Vec<&str> = base.to_vec();
            with.push("--experimental-moe");
            assert!(experimental_moe_of(&with), "{with:?}");
        }
    }

    #[test]
    fn load_opts_carries_experimental_moe() {
        for flag in [false, true] {
            let o = load_opts(8192, false, false, Some("cpu"), false, flag).unwrap();
            assert_eq!(o.experimental_moe, flag);
        }
    }
}

/// 0.1.2: `run --max-tokens` and the reply cap.
#[cfg(test)]
mod run_max_tokens_tests {
    use super::run_max_tokens;

    #[test]
    fn run_max_tokens_is_held_to_half_the_context() {
        assert_eq!(run_max_tokens(256, 2048), 256);
        assert_eq!(run_max_tokens(1024, 2048), 1024);
        assert_eq!(run_max_tokens(1025, 2048), 1024);
        assert_eq!(run_max_tokens(100_000, 8192), 4096);
        assert_eq!(run_max_tokens(5, 1), 1);
    }
}

/// 0.1.2: `run --hide-thinking`.
#[cfg(test)]
mod hide_thinking_tests {
    use super::{run_stdout_body, Cli, Commands};
    use artificer_runtime::FinishReason;
    use clap::{CommandFactory, Parser};

    fn run_flag(args: &[&str]) -> Option<bool> {
        match Cli::try_parse_from(args.iter().copied()).unwrap().command {
            Commands::Run { hide_thinking, .. } => Some(hide_thinking),
            _ => None,
        }
    }

    #[test]
    fn hide_thinking_parses_on_run_and_defaults_off() {
        assert_eq!(
            run_flag(&["artificer", "run", "m.gguf", "-p", "hi"]),
            Some(false)
        );
        assert_eq!(
            run_flag(&["artificer", "run", "m.gguf", "-p", "hi", "--hide-thinking"]),
            Some(true)
        );
    }

    #[test]
    fn hide_thinking_is_run_only() {
        for args in [
            &["artificer", "bench", "m.gguf", "--hide-thinking"][..],
            &["artificer", "serve", "m.gguf", "--hide-thinking"][..],
            &["artificer", "mcp", "m.gguf", "--hide-thinking"][..],
        ] {
            assert!(
                Cli::try_parse_from(args.iter().copied()).is_err(),
                "unexpectedly accepted {args:?}"
            );
        }
    }

    #[test]
    fn hide_thinking_help_is_one_plain_line() {
        let help = Cli::command()
            .find_subcommand("run")
            .expect("run")
            .clone()
            .render_long_help()
            .to_string();
        assert!(help.contains("--hide-thinking"), "{help}");
        // clap drops the trailing period from the doc comment.
        assert!(
            help.contains("Hide <think>…</think> reasoning from stdout"),
            "{help}"
        );
        let line = help
            .lines()
            .find(|l| l.contains("Hide <think>"))
            .expect("help line");
        assert!(
            !line.contains("Hide <think>") || line.contains("reasoning from stdout"),
            "help wrapped: {line:?}"
        );
    }

    #[test]
    fn run_stdout_flag_off_is_byte_identical_to_trim() {
        for text in [
            "plain answer\n",
            "<think>plan</think>\nanswer\n",
            "  leading and trailing  \n",
            "We need a factorial.\n</think>\ncode",
            "",
        ] {
            let got = run_stdout_body(text, false, true, FinishReason::Stop);
            assert_eq!(got, text.trim(), "{text:?}");
        }
    }

    #[test]
    fn run_stdout_flag_on_strips_think_cases() {
        // explicit block
        assert_eq!(
            run_stdout_body(
                "<think>\nplan\n</think>\n\nThe sky is blue.\n",
                true,
                false,
                FinishReason::Stop
            ),
            "The sky is blue."
        );
        // bare leading </think> (prompt opens thinking)
        assert_eq!(
            run_stdout_body(
                "reasoning...\n</think>\nThe answer.\n",
                true,
                true,
                FinishReason::Stop
            ),
            "The answer."
        );
        // no tags
        assert_eq!(
            run_stdout_body("Hello there.\n", true, false, FinishReason::Stop),
            "Hello there."
        );
        // unterminated <think>
        assert_eq!(
            run_stdout_body("<think>half a thought", true, false, FinishReason::Length),
            ""
        );
        // tags split across chunks is covered in artificer-runtime; the CLI body
        // is the same hide_thinking one-shot over the finished text.
    }
}

/// `--mmproj` may name a pulled projector reference when it is not an existing file.
fn resolve_mmproj(mut vision: ServeVisionArgs) -> Result<ServeVisionArgs> {
    if let Some(p) = vision.mmproj.take() {
        vision.mmproj = Some(artificer_cli::model_store::resolve_arg(p)?);
    }
    Ok(vision)
}

#[cfg(feature = "pull")]
fn cmd_pull(
    target: String,
    file: Option<String>,
    mmproj: Option<String>,
    revision: String,
    sha256: Option<String>,
) -> Result<()> {
    let mut positional = vec![target];
    positional.extend(file);
    let req = artificer_cli::model_store::parse_pull_args(
        &positional,
        mmproj.as_deref(),
        Some(&revision),
        sha256.as_deref(),
    )?;
    let store = artificer_cli::model_store::store_dir()?;
    let opts = artificer_cli::pull::PullOptions::production();
    let mut out = std::io::stdout().lock();
    artificer_cli::pull::pull(&store, &req, &opts, &mut out)
}

#[cfg(not(feature = "pull"))]
fn cmd_pull(
    _target: String,
    _file: Option<String>,
    _mmproj: Option<String>,
    _revision: String,
    _sha256: Option<String>,
) -> Result<()> {
    anyhow::bail!(
        "this build of artificer was compiled without download support (the `pull` feature is disabled); download the GGUF file yourself and pass its path"
    )
}
