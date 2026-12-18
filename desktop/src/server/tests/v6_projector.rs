//! 0.2.0 vision (V6): unit tests for projector wiring in `ServerConfig::mmproj_path`
//! and `Runtime::release_for_projector` (reused refusal, built-in stop, stuck-thread error).

use super::*;

fn temp_gguf(tag: &str, name: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("desktop-v6-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, b"GGUF").unwrap();
    (dir, p)
}

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct ClearProjector {
    dir: Option<PathBuf>,
}

impl Drop for ClearProjector {
    fn drop(&mut self) {
        crate::vision::clear_mmproj();
        if let Some(d) = self.dir.take() {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

#[test]
fn v6_release_for_projector_refuses_reused_server() {
    let ext = External::start(ARTIFICER_HEALTH, MODELS);
    let (_events, emit) = recorder();
    let rt = Runtime::new(
        &ext.addr,
        real_bind(),
        fake_serve(Arc::default(), Arc::default()),
        emit,
    );
    let found = rt.ensure("/models/m.gguf").unwrap();
    assert!(found.reused);
    assert!(rt.is_reused());

    let err = rt.release_for_projector().unwrap_err();
    assert_eq!(err, REUSED_PROJECTOR);
    assert!(rt.is_reused(), "reused server stays active");
    assert!(ext.running(), "external server was not stopped");
}

#[test]
fn v6_release_for_projector_stops_builtin_and_errors_when_stuck() {
    let (mdir, mpath) = temp_gguf("stuck", "m.gguf");
    let mstr = mpath.to_str().unwrap();
    let _mclean = TempDir(mdir);

    // 1. Happy path: a normal built-in server stops cleanly.
    let (_events, emit) = recorder();
    let rt = Runtime::new(
        unused_addr(),
        real_bind(),
        fake_serve(Arc::default(), Arc::default()),
        emit,
    );
    let found = rt.ensure(mstr).unwrap();
    assert!(!found.reused);
    assert!(!rt.is_reused());
    rt.release_for_projector().unwrap();
    assert!(matches!(lock(&rt.state).active, Active::None));

    // 2. Stuck path: if the server thread ignores shutdown past EXIT_JOIN, return still_stopping.
    let release = Arc::new(AtomicBool::new(false));
    let release_srv = Arc::clone(&release);
    let serve_stuck: Arc<ServeFn> = Arc::new(move |listener, _cfg, _shutdown| {
        fake_http(
            listener,
            ARTIFICER_HEALTH,
            MODELS,
            || release_srv.load(Ordering::SeqCst),
            None,
        )
    });
    let (_events2, emit2) = recorder();
    let rt2 = Runtime::new(unused_addr(), real_bind(), serve_stuck, emit2);
    rt2.ensure(mstr).unwrap();

    let err = rt2.release_for_projector().unwrap_err();
    assert_eq!(err, Runtime::still_stopping());

    // Unblock the stuck thread and join it cleanly so nothing leaks.
    release.store(true, Ordering::SeqCst);
    assert!(rt2.shutdown(EXIT_JOIN));
}

#[test]
fn v6_builtin_start_passes_chosen_mmproj_path_to_server_config() {
    let _lock = crate::vision::MMPROJ_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (dir, proj) = temp_gguf("proj", "proj.gguf");
    let model = dir.join("m.gguf");
    std::fs::write(&model, b"GGUF").unwrap();
    let mstr = model.to_str().unwrap();
    let _cleanup = ClearProjector {
        dir: Some(dir.clone()),
    };

    let seen: Arc<Mutex<Vec<Option<PathBuf>>>> = Arc::default();
    let seen_srv = Arc::clone(&seen);
    let serve_capture: Arc<ServeFn> = Arc::new(move |listener, cfg, shutdown| {
        lock(&seen_srv).push(cfg.mmproj_path.clone());
        fake_http(
            listener,
            ARTIFICER_HEALTH,
            MODELS,
            || shutdown.0.is_triggered(),
            None,
        )
    });

    let (_events, emit) = recorder();
    let rt = Runtime::new(unused_addr(), real_bind(), serve_capture, emit);

    crate::vision::set_mmproj(proj.to_str().unwrap()).unwrap();
    rt.ensure(mstr).unwrap();
    assert_eq!(lock(&seen).as_slice(), &[Some(proj.clone())]);

    crate::vision::clear_mmproj();
    rt.release_for_projector().unwrap();
    rt.ensure(mstr).unwrap();
    assert_eq!(lock(&seen).as_slice(), &[Some(proj), None]);
    assert!(rt.shutdown(EXIT_JOIN));
}
