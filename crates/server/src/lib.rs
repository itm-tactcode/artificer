//! OpenAI-compatible HTTP server + MCP surface.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/models/load` (in-process GGUF swap: `{"path":"<absolute>"}`)
//! - `POST /v1/chat/completions` (non-streaming + SSE; OpenAI tools / tool_calls)
//! - `POST /mcp` (MCP JSON-RPC: initialize, tools/list, tools/call, …)
//!
//! Stdio MCP: [`serve_mcp_stdio`] / CLI `artificer mcp`.

mod api_types;
mod compress;
mod config;
mod error;
#[cfg(test)]
mod hardening_tests;
mod mcp;
mod metrics;
mod prompt;
mod routes;
/// 0.2.0 V6: one-shot generation with images for `artificer run --image`.
mod run_images;
mod security;
#[cfg(test)]
#[path = "../../runtime/tests/common/mod.rs"]
mod test_common;
#[cfg(test)]
mod tests_0_1_2;
#[cfg(test)]
mod tests_overflow_defaults_and_triggers;
#[cfg(test)]
mod tests_llama_tool_call_end;
#[cfg(test)]
mod tests_pre_load_error;
#[cfg(test)]
mod tests_prefix_reuse;
#[cfg(test)]
mod tests_session_caps;
#[cfg(test)]
mod tests_small_model_gate;
#[cfg(test)]
mod tests_think_toolcalls;
#[cfg(test)]
mod tests_thinking;
#[cfg(test)]
mod tests_toolcalls;
#[cfg(test)]
mod tests_tools_budget;
#[cfg(test)]
mod tests_undeclared_toolcall;
mod thinking;
mod tools;
mod vision;

use std::sync::Arc;
use std::time::Instant;

use artificer_runtime::Engine;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::Router;
use tokio::sync::Mutex;
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;

/// `serve --overflow` / `mcp --overflow` and the request's `overflow` field.
pub use compress::Overflow as OverflowMode;
pub use config::{is_loopback_host, ApiKey, RequestLimits, ServerConfig};
pub use error::{Result, ServerError};
pub use mcp::{serve_stdio as serve_mcp_stdio, McpOptions, McpState};
use metrics::ServerMetrics;
use routes::{cancel_chat, health, list_models, load_model, skip_chat, AppState};
pub use run_images::generate_once_with_images;
pub use vision::{
    VisionLimits, VisionState, DEFAULT_ENCODE_TIMEOUT_SECS, DEFAULT_MAX_REQUEST_DECODED_BYTES,
    IMAGE_SUMMARY_PLACEHOLDER,
};

/// The `host:port` string [`bind`] resolves. A bare IPv6 literal gets brackets (`::` becomes
/// `[::]:port`, not the unparsable `:::port`), and `localhost` binds `127.0.0.1`, the default
/// and the address the desktop app probes, instead of whichever address the resolver lists
/// first (often `::1`). Everything else is `"{host}:{port}"` unchanged.
pub fn bind_addr(host: &str, port: u16) -> String {
    if host.eq_ignore_ascii_case("localhost") {
        format!("127.0.0.1:{port}")
    } else if host.parse::<std::net::Ipv6Addr>().is_ok() {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Bind `host:port` for the HTTP server, before any model is loaded.
///
/// `port` 0 asks the OS for a free port; read it back with
/// [`std::net::TcpListener::local_addr`]. The address is resolved exactly as the server always
/// has (`"{host}:{port}"` through tokio's `TcpListener::bind`, so `SO_REUSEADDR` stays on for
/// Unix). The returned listener is non-blocking and ready for [`serve_with_listener`].
///
/// Safe to call from any thread, including from inside another tokio runtime: the bind runs on
/// a short-lived helper thread with its own current-thread runtime.
pub fn bind(host: &str, port: u16) -> std::io::Result<std::net::TcpListener> {
    let addr = bind_addr(host, port);
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_io()
                    .build()?;
                rt.block_on(async { tokio::net::TcpListener::bind(&addr).await?.into_std() })
            })
            .join()
            .unwrap_or_else(|_| Err(std::io::Error::other("bind thread panicked")))
    })
}

/// How long `artificer serve` waits for open connections after a stop signal before it
/// exits anyway.
const SHUTDOWN_DRAIN: std::time::Duration = std::time::Duration::from_secs(10);

/// Load the `--mmproj` vision projector for `engine` (0.2.0 vision). The path is the user's
/// explicit flag (no sibling discovery) and appears in no log line or error: projector errors
/// carry only an I/O error kind or metadata facts. Vision runs on the CPU backend only in 0.2.0.
fn load_vision(
    path: &std::path::Path,
    engine: &Engine,
    limits: vision::VisionLimits,
) -> Result<vision::VisionState> {
    if engine.backend_kind() != artificer_runtime::BackendKind::Cpu {
        return Err(ServerError::Other(
            "--mmproj needs the CPU backend in this release (image input on CUDA comes later); \
             start without --backend cuda"
                .into(),
        ));
    }
    let t0 = Instant::now();
    let mmproj = artificer_core::vision::Mmproj::load(path).map_err(|e| {
        ServerError::Other(format!("cannot load the vision projector (--mmproj): {e}"))
    })?;
    let state = vision::VisionState::new(mmproj, engine.model(), limits)
        .map_err(|e| ServerError::Other(format!("--mmproj: {e}")))?;
    let l = state.limits();
    tracing::info!(
        "vision projector ready in {:.2}s ({}, {} tokens per tile); images: up to {} per \
         request, {} bytes, {} px per side, {} px; the request body cap grows by {} bytes while a projector is loaded",
        t0.elapsed().as_secs_f32(),
        state.projector().as_str(),
        state.tokens_per_tile(),
        l.max_images,
        l.max_image_bytes,
        l.max_side,
        l.max_pixels,
        l.body_cap(0),
    );
    Ok(state)
}

/// Resolves when the process is asked to stop, and names the signal.
///
/// Unix: SIGTERM or SIGINT (Ctrl+C). Windows has no POSIX signals: only Ctrl+C is handled
/// (tokio's `ctrl_c`); closing the console window or killing the process (for example with
/// `taskkill`) ends it at once, with no drain.
///
/// The handlers are installed when this future is first polled, which `serve` does only once
/// the model is loaded and the port is serving. Until then the default disposition applies,
/// so Ctrl+C or SIGTERM during a long model load still ends the process immediately.
#[cfg(unix)]
async fn stop_signal() -> &'static str {
    use tokio::signal::unix::{signal, SignalKind};
    async fn one(kind: SignalKind, name: &'static str) -> &'static str {
        match signal(kind) {
            Ok(mut s) => {
                s.recv().await;
                name
            }
            Err(e) => {
                tracing::warn!("cannot listen for {name}: {e}");
                std::future::pending().await
            }
        }
    }
    tokio::select! {
        n = one(SignalKind::terminate(), "SIGTERM") => n,
        n = one(SignalKind::interrupt(), "SIGINT") => n,
    }
}

/// See the Unix version: here only Ctrl+C is handled.
#[cfg(not(unix))]
async fn stop_signal() -> &'static str {
    match tokio::signal::ctrl_c().await {
        Ok(()) => "Ctrl+C",
        Err(e) => {
            tracing::warn!("cannot listen for Ctrl+C: {e}");
            std::future::pending().await
        }
    }
}

/// [`stop_signal`] plus the one log line `artificer serve` prints when it fires.
async fn shutdown_signal() {
    let name = stop_signal().await;
    tracing::info!(
        "received {name}: shutting down (stopping the in-flight reply, waiting up to {}s for open connections)",
        SHUTDOWN_DRAIN.as_secs()
    );
}

/// Bind, load, and serve until the process is asked to stop (the CLI's `artificer serve`):
/// SIGTERM or SIGINT (Ctrl+C) on Unix, Ctrl+C on Windows (see [`stop_signal`]).
///
/// On a stop the listener closes, the in-flight generation is cancelled (a stream ends with
/// its final chunk, `finish_reason: "user"`, and `[DONE]`, as for `POST /v1/chat/cancel`) and
/// open connections get up to 10 s to finish before this returns. A model load already in
/// progress is not interrupted by the handlers; the default signal action ends it.
///
/// The port is bound first ([`bind`]), so a busy or forbidden port is reported before a
/// multi-GB model is loaded. A non-loopback `host` with no API key is refused before the
/// bind (see [`ServerConfig::check_bind_security`]).
pub async fn serve(cfg: ServerConfig) -> Result<()> {
    cfg.check_bind_security()
        .map_err(ServerError::InsecureBind)?;
    let listener = bind(&cfg.host, cfg.port).map_err(|source| ServerError::Bind {
        addr: bind_addr(&cfg.host, cfg.port),
        source,
    })?;
    serve_impl(listener, cfg, shutdown_signal(), Some(SHUTDOWN_DRAIN)).await
}

/// Load the model in `cfg`, then serve on an already-bound `listener` until `shutdown`
/// completes (graceful: in-flight requests finish first).
///
/// `cfg.host` / `cfg.port` are used only for the log line and the non-loopback warnings; the
/// socket is `listener`. Model load failures return [`ServerError::Runtime`] and nothing is
/// served. A non-loopback `cfg.host` with no API key returns [`ServerError::InsecureBind`]
/// before the model is touched, unless `cfg.allow_insecure_bind`.
pub async fn serve_with_listener<F>(
    listener: std::net::TcpListener,
    cfg: ServerConfig,
    shutdown: F,
) -> Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    serve_impl(listener, cfg, shutdown, None).await
}

/// [`serve_with_listener`] with an optional bounded drain. With `drain: Some(limit)`, a
/// shutdown also cancels the in-flight generation (and any that starts later), and the
/// server stops waiting for open connections after `limit`. With `None` the shutdown only
/// stops accepting and waits for in-flight requests, however long they take.
async fn serve_impl<F>(
    listener: std::net::TcpListener,
    cfg: ServerConfig,
    shutdown: F,
    drain: Option<std::time::Duration>,
) -> Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    cfg.check_bind_security()
        .map_err(ServerError::InsecureBind)?;
    if !cfg.is_loopback_host() && cfg.api_key.is_none() {
        tracing::warn!(
            "binding to non-loopback address {} — this exposes an unauthenticated inference API",
            cfg.host
        );
    }
    if cfg.permissive_cors && !cfg.is_loopback_host() {
        tracing::warn!("permissive CORS enabled on non-loopback bind");
    }
    listener.set_nonblocking(true)?;
    let local = listener.local_addr()?;
    // Host / Origin are checked against the port actually bound (the desktop binds :0).
    let security =
        Arc::new(security::Security::new(&cfg, local.port()).map_err(ServerError::Other)?);
    if cfg.api_key.is_some() {
        tracing::info!("API key required on every route except GET /health");
    }
    let listener = tokio::net::TcpListener::from_std(listener)?;
    tracing::info!("loading model {} ...", cfg.model_path.display());
    let t0 = Instant::now();
    let load_opts = cfg.load_opts.clone().unwrap_or_default();
    let mut engine =
        Engine::load_with(&cfg.model_path, load_opts.clone()).map_err(ServerError::from)?;
    // KV-prefix reuse across chat turns (CPU only); `ARTIFICER_KV_PREFIX_REUSE=0` turns it off.
    engine.set_prefix_reuse(artificer_runtime::prefix_reuse_from_env());
    tracing::info!(
        "kv prefix reuse: {}",
        if engine.prefix_reuse_active() {
            "on"
        } else {
            "off"
        }
    );
    if let Some(w) = engine.moe_warning() {
        tracing::warn!("{w}");
    }
    if let Some(r) = engine.context_report {
        if r.capped {
            tracing::info!(
                "context capped {} → {} (KV ~{:.1} MiB)",
                r.requested_ctx,
                r.effective_ctx,
                r.kv_bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }
    tracing::info!(
        "model ready in {:.2}s (arch={}, layers={}, embd={}, n_ctx={})",
        t0.elapsed().as_secs_f32(),
        engine.model().config.arch_str,
        engine.model().config.n_layer,
        engine.model().config.n_embd,
        engine.model().config.n_ctx
    );

    let backend = engine.backend_status().clone();
    if let Some(reason) = &backend.fallback_reason {
        tracing::warn!("CUDA requested but running on CPU: {reason}");
    } else {
        tracing::info!(
            "backend: {}{}",
            backend.active,
            backend
                .device
                .as_deref()
                .map(|d| format!(" ({d})"))
                .unwrap_or_default()
        );
    }
    let control = routes::ChatControl::for_engine(&engine);
    if let Some(path) = &cfg.mmproj_path {
        control.set_vision(Some(Arc::new(load_vision(
            path,
            &engine,
            cfg.vision_limits,
        )?)));
    }
    tracing::info!(
        template_opens_think = control.template_opens_think(),
        "chat template probed"
    );
    // The overflow and reply-cap flags are checked against the context the model actually
    // got (after auto-ctx) and the backend in use (0.1.2).
    let defaults = compress::CompressSettings::default();
    let serve_settings = routes::ServeSettings {
        overflow: cfg.overflow_default,
        max_reply_tokens: cfg.max_reply_tokens,
        compress: compress::CompressSettings {
            compress_at: cfg.compress_at.unwrap_or(defaults.compress_at),
            summary_target: cfg.summary_target.unwrap_or(defaults.summary_target),
        },
        compress_at_set: cfg.compress_at.is_some(),
        summary_target_set: cfg.summary_target.is_some(),
    };
    routes::check_serve_settings(&serve_settings, &backend, control.n_ctx())
        .map_err(ServerError::Other)?;
    control.set_allow_small_compress(
        cfg.allow_small_model_compress || compress::allow_small_model_compress_from_env(),
    );
    if cfg.overflow_default == Some(OverflowMode::Compress) && control.compress_gated() {
        return Err(ServerError::Other(mcp::small_model_flag_error(
            control.n_params(),
        )));
    }
    if compress::below_compress_gate(control.n_params()) {
        tracing::info!(
            n_params = control.n_params(),
            override_set = control.allow_small_compress(),
            "model is under 1B parameters: overflow defaults to drop and compress needs \
             --allow-small-model-compress"
        );
    }
    if control.template_source() == "vicuna_fallback" {
        tracing::warn!(
            "the model's chat template is missing or failed to render; using the built-in \
             Vicuna-style fallback, which may mis-prompt a model trained on another format"
        );
    }
    control.configure(serve_settings);
    let mut limits = cfg.limits.clone();
    limits.max_tokens = control.max_reply_tokens();
    tracing::info!(
        "overflow: {} ({}), max reply tokens: {}, compress_at: {:.2}, summary_target: {:.2}",
        control.overflow_for(None, &backend).as_str(),
        if cfg.overflow_default.is_some() {
            "--overflow".to_owned()
        } else {
            format!("default for {}", backend.active)
        },
        limits.max_tokens,
        serve_settings.compress.compress_at,
        serve_settings.compress.summary_target,
    );
    let state = Arc::new(AppState {
        control,
        backend: tokio::sync::RwLock::new(backend),
        engine: Mutex::new(engine),
        model_id: tokio::sync::RwLock::new(cfg.model_id.clone()),
        load_opts,
        limits,
        metrics: ServerMetrics::default(),
    });

    let routes = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/models/load", post(load_model))
        .route("/v1/chat/completions", post(routes::chat_completions_http))
        .route("/v1/chat/cancel", post(cancel_chat))
        .route("/v1/chat/skip", post(skip_chat))
        .route("/mcp", post(mcp::mcp_http))
        .layer(DefaultBodyLimit::max(cfg.limits.max_body_bytes));
    let mut app = security::apply(routes, security)
        .layer(TraceLayer::new_for_http())
        .with_state(Arc::clone(&state));

    if cfg.permissive_cors {
        app = app.layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        );
    }

    // The address actually bound (OS-assigned port for port 0, 127.0.0.1 for `localhost`).
    let addr = local.to_string();
    tracing::info!("OpenAI-compatible server listening on http://{addr}");
    tracing::info!("  GET  /health");
    tracing::info!("  GET  /v1/models");
    tracing::info!("  POST /v1/models/load");
    tracing::info!("  POST /v1/chat/completions  (tools / tool_calls supported)");
    tracing::info!("  POST /v1/chat/cancel       (stop the in-flight completion)");
    tracing::info!("  POST /v1/chat/skip         (skip compressing; never stops a reply)");
    tracing::info!("  POST /mcp                  (MCP JSON-RPC)");

    let (stopping_tx, stopping_rx) = tokio::sync::oneshot::channel::<()>();
    let state_stop = Arc::clone(&state);
    let on_shutdown = async move {
        shutdown.await;
        if drain.is_some() {
            // Without this a long reply would hold the drain open for its whole length.
            if let Some(id) = state_stop.control.begin_shutdown() {
                tracing::info!(%id, "stopping the in-flight completion");
            }
        }
        let _ = stopping_tx.send(());
    };
    let server = axum::serve(listener, app).with_graceful_shutdown(on_shutdown);
    let Some(limit) = drain else {
        server.await?;
        return Ok(());
    };
    let server = std::future::IntoFuture::into_future(server);
    tokio::pin!(server);
    tokio::select! {
        done = &mut server => done?,
        () = async {
            if stopping_rx.await.is_ok() {
                tokio::time::sleep(limit).await;
            } else {
                std::future::pending::<()>().await;
            }
        } => tracing::warn!(
            "open connections did not close within {}s; exiting anyway",
            limit.as_secs()
        ),
    }
    Ok(())
}

/// Blocking entry used by the CLI (`artificer serve`): runs [`serve`], so SIGTERM / SIGINT
/// (Ctrl+C on Windows) stop it gracefully.
pub fn serve_blocking(cfg: ServerConfig) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let out = rt.block_on(serve(cfg));
    // A generation is cancelled within a token, so this is normally instant; the bound keeps
    // a stuck blocking task (say a model swap mid-load) from holding the exit.
    rt.shutdown_timeout(SHUTDOWN_DRAIN);
    out
}

/// Blocking [`serve_with_listener`] on its own multi-thread runtime, for an embedding app that
/// runs the server on a dedicated `std::thread` (the desktop window). Returns when `shutdown`
/// completes and in-flight requests have finished, or on a load/serve error.
pub fn serve_with_listener_blocking<F>(
    listener: std::net::TcpListener,
    cfg: ServerConfig,
    shutdown: F,
) -> Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(serve_with_listener(listener, cfg, shutdown))
}

/// Load model and run MCP over stdio (blocking), with the default overflow and reply cap.
pub fn serve_mcp_stdio_blocking(
    model_path: impl AsRef<std::path::Path>,
    model_id: impl Into<String>,
    load_opts: artificer_runtime::EngineLoadOptions,
) -> Result<()> {
    serve_mcp_stdio_blocking_with(model_path, model_id, load_opts, McpOptions::default())
}

/// [`serve_mcp_stdio_blocking`] with the `artificer mcp` flags (`--overflow`,
/// `--max-reply-tokens`), checked against the loaded model before serving.
pub fn serve_mcp_stdio_blocking_with(
    model_path: impl AsRef<std::path::Path>,
    model_id: impl Into<String>,
    load_opts: artificer_runtime::EngineLoadOptions,
    opts: McpOptions,
) -> Result<()> {
    let model_path = model_path.as_ref();
    tracing::info!("loading model {} for MCP ...", model_path.display());
    let t0 = Instant::now();
    let engine = Engine::load_with(model_path, load_opts).map_err(ServerError::from)?;
    if let Some(w) = engine.moe_warning() {
        tracing::warn!("{w}");
    }
    tracing::info!(
        "model ready in {:.2}s (arch={}, layers={}, embd={}, n_ctx={})",
        t0.elapsed().as_secs_f32(),
        engine.model().config.arch_str,
        engine.model().config.n_layer,
        engine.model().config.n_embd,
        engine.model().config.n_ctx
    );
    let mut state = McpState::from_engine(engine, model_id.into());
    state.configure(opts).map_err(ServerError::Other)?;
    serve_mcp_stdio(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn cfg_for(model: &std::path::Path, port: u16) -> ServerConfig {
        ServerConfig {
            port,
            model_path: model.to_path_buf(),
            ..ServerConfig::default()
        }
    }

    #[test]
    fn bind_port_zero_reads_back_a_real_port() {
        let listener = bind("127.0.0.1", 0).unwrap();
        let addr = listener.local_addr().unwrap();
        assert!(addr.ip().is_loopback());
        assert_ne!(addr.port(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn bind_works_inside_a_runtime() {
        let listener = bind("127.0.0.1", 0).unwrap();
        assert_ne!(listener.local_addr().unwrap().port(), 0);
    }

    #[test]
    fn bind_on_a_busy_port_fails_before_any_model_is_touched() {
        let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = held.local_addr().unwrap().port();
        // The model path does not exist: a bind-first server must report the port, not the file.
        let err = serve_blocking(cfg_for(
            std::path::Path::new("/nonexistent/artificer-bind-first.gguf"),
            port,
        ))
        .unwrap_err();
        match err {
            ServerError::Bind { addr, source } => {
                assert_eq!(addr, format!("127.0.0.1:{port}"));
                assert_eq!(source.kind(), std::io::ErrorKind::AddrInUse, "{source}");
            }
            other => panic!("expected a bind error, got {other:?}"),
        }
    }

    #[test]
    fn bad_model_on_a_bound_listener_is_a_load_error() {
        let listener = bind("127.0.0.1", 0).unwrap();
        let err = serve_with_listener_blocking(
            listener,
            cfg_for(
                std::path::Path::new("/nonexistent/artificer-bind-first.gguf"),
                0,
            ),
            std::future::pending::<()>(),
        )
        .unwrap_err();
        assert!(matches!(err, ServerError::Runtime(_)), "{err:?}");
    }

    #[test]
    fn shutdown_signal_stops_a_serving_server() {
        let Some(model) = crate::test_common::test_model("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        let listener = bind("127.0.0.1", 0).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let server = std::thread::spawn(move || {
            serve_with_listener_blocking(listener, cfg_for(&model, 0), async {
                let _ = rx.await;
            })
        });
        // Wait until /health answers on the read-back port.
        let deadline = std::time::Instant::now() + Duration::from_secs(120);
        let mut up = false;
        while std::time::Instant::now() < deadline {
            if let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
                use std::io::{Read, Write};
                let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = s.write_all(
                    b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                );
                let mut reply = String::new();
                let _ = s.read_to_string(&mut reply);
                if reply.starts_with("HTTP/1.1 200") && reply.contains("\"status\":\"ok\"") {
                    up = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(up, "server never answered /health on port {port}");
        tx.send(()).unwrap();
        let started = std::time::Instant::now();
        while !server.is_finished() {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "server did not stop after the shutdown signal"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        server.join().unwrap().unwrap();
        // The port is free again.
        assert!(std::net::TcpListener::bind(("127.0.0.1", port)).is_ok());
    }

    /// Unix: `stop_signal` resolves on SIGTERM. (Windows has no SIGTERM: there only Ctrl+C
    /// is handled, which a test cannot raise, so this test is Unix-only.)
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stop_signal_resolves_on_sigterm() {
        use tokio::signal::unix::{signal, SignalKind};
        // Installed first, so the test process survives the signals below even before
        // `stop_signal` is listening.
        let _guard = signal(SignalKind::terminate()).unwrap();
        let waiter = tokio::spawn(stop_signal());
        let pid = std::process::id().to_string();
        let name = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if waiter.is_finished() {
                    return waiter.await.unwrap();
                }
                let _ = std::process::Command::new("kill")
                    .args(["-TERM", &pid])
                    .status();
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("stop_signal did not resolve after SIGTERM");
        assert_eq!(name, "SIGTERM");
    }

    /// Read from `s` until `needle` has appeared in the accumulated text.
    fn read_until(s: &mut std::net::TcpStream, seen: &mut String, needle: &str) {
        use std::io::Read;
        let mut buf = [0u8; 4096];
        while !seen.contains(needle) {
            let n = s.read(&mut buf).expect("read from server");
            assert!(n > 0, "connection closed before {needle:?}; got: {seen}");
            seen.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
    }

    /// A shutdown while a reply is streaming cancels it: the stream ends cleanly (final
    /// chunk `finish_reason: "user"` and `[DONE]`), the server returns well inside the drain
    /// bound, and the port is free again. Without the cancel, a 400-token reply would hold
    /// the graceful shutdown open for its whole length.
    #[test]
    fn shutdown_cancels_an_in_flight_stream_and_returns() {
        use std::io::Write;
        let Some(model) = crate::test_common::test_model("tiny-vicuna-1b.q4_k_m.gguf") else {
            return;
        };
        let listener = bind("127.0.0.1", 0).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let server = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .unwrap();
            let out = rt.block_on(serve_impl(
                listener,
                cfg_for(&model, 0),
                async {
                    let _ = rx.await;
                },
                Some(SHUTDOWN_DRAIN),
            ));
            rt.shutdown_timeout(SHUTDOWN_DRAIN);
            out
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(120);
        let mut s = loop {
            assert!(std::time::Instant::now() < deadline, "server never came up");
            match std::net::TcpStream::connect(("127.0.0.1", port)) {
                Ok(s) => break s,
                Err(_) => std::thread::sleep(Duration::from_millis(100)),
            }
        };
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "Write a very long story about a dragon, at least 500 words."}],
            "max_tokens": 400,
            "temperature": 0,
            "stream": true,
        })
        .to_string();
        write!(
            s,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
             Content-Type: application/json\r\nConnection: close\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut seen = String::new();
        read_until(&mut s, &mut seen, "\"content\":\"");
        let stop = std::time::Instant::now();
        tx.send(()).unwrap();
        read_until(&mut s, &mut seen, "[DONE]");
        assert!(
            seen.contains("\"finish_reason\":\"user\""),
            "stream did not end as a user stop: {seen}"
        );
        let deadline = SHUTDOWN_DRAIN + Duration::from_secs(5);
        while !server.is_finished() {
            assert!(
                stop.elapsed() < deadline,
                "server did not return after the shutdown"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        server.join().unwrap().unwrap();
        assert!(
            stop.elapsed() < SHUTDOWN_DRAIN,
            "waited out the drain instead of cancelling: {:?}",
            stop.elapsed()
        );
        assert!(std::net::TcpListener::bind(("127.0.0.1", port)).is_ok());
    }
}

#[cfg(test)]
mod bind_addr_tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};

    #[test]
    fn bind_addr_brackets_ipv6_and_maps_localhost() {
        for (host, want) in [
            ("::", "[::]:8080"),
            ("[::]", "[::]:8080"),
            ("::1", "[::1]:8080"),
            ("[::1]", "[::1]:8080"),
            ("fe80::1", "[fe80::1]:8080"),
            ("127.0.0.1", "127.0.0.1:8080"),
            ("127.0.0.2", "127.0.0.2:8080"),
            ("0.0.0.0", "0.0.0.0:8080"),
            ("localhost", "127.0.0.1:8080"),
            ("box.lan", "box.lan:8080"),
        ] {
            assert_eq!(bind_addr(host, 8080), want, "{host}");
        }
        for host in ["::", "[::]", "::1", "[::1]", "fe80::1"] {
            let addr = bind_addr(host, 8080);
            assert!(addr.parse::<SocketAddr>().is_ok(), "{host}: {addr}");
        }
    }

    #[test]
    fn bind_localhost_listens_on_ipv4_loopback() {
        let listener = bind("localhost", 0).unwrap();
        assert_eq!(
            listener.local_addr().unwrap().ip(),
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        );
    }

    #[test]
    fn bind_bare_ipv6_loopback() {
        for host in ["::1", "[::1]"] {
            match bind(host, 0) {
                Ok(listener) => assert!(listener.local_addr().unwrap().is_ipv6(), "{host}"),
                // A runner without IPv6 can't bind ::1 at all; the format test above still ran.
                Err(e) if e.kind() == std::io::ErrorKind::AddrNotAvailable => {
                    eprintln!("skipping {host}: no IPv6 loopback ({e})");
                }
                Err(e) => panic!("{host}: {e}"),
            }
        }
    }
}
