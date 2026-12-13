//! Windows loader for the CUDA libraries: `LoadLibraryExW` / `GetProcAddress` through raw
//! `kernel32` FFI (no extra crate). The Linux loader (`dlopen`) is in `cuda.rs`.
//!
//! Search rules, so a DLL is never picked up from the current directory or from PATH:
//! - Toolkit DLLs (CUDA runtime, cuBLAS, NVRTC): the bare file name with
//!   `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` (application folder, System32). Then, if CUDA_PATH is a plain local
//!   absolute path (see `normalize_cuda_path` in `dll_names.rs`), `<CUDA_PATH>\bin\x64\<name>` and
//!   `<CUDA_PATH>\bin\<name>` as full paths with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` plus
//!   `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`, so a DLL's own dependencies (cuBLAS needs cublasLt, NVRTC needs
//!   its builtins DLL) are found in the same folder.
//! - The NVIDIA driver (`nvcuda.dll`): the bare name with `LOAD_LIBRARY_SEARCH_SYSTEM32` only. Neither the
//!   application folder nor CUDA_PATH is used for it.
//!
//! Error messages name the bare DLLs only; they never carry CUDA_PATH or a resolved path.
//!
//! This code is compile-checked in CI and has not been run on a Windows machine with an NVIDIA GPU.

use std::ffi::CString;
use std::os::raw::c_void;

use super::dll_names::{
    cuda_path_candidates, is_bare_dll_name, normalize_cuda_path, to_wide_nul,
    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    LOAD_LIBRARY_SEARCH_SYSTEM32,
};
use crate::error::{CoreError, Result};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(
        lp_lib_file_name: *const u16,
        h_file: *mut c_void,
        dw_flags: u32,
    ) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
}

/// `LoadLibraryExW` on a NUL-terminated wide string; null when it fails.
fn load(wide_nul: &[u16], flags: u32) -> *mut c_void {
    debug_assert_eq!(wide_nul.last(), Some(&0));
    // SAFETY: `wide_nul` is NUL-terminated UTF-16 that outlives the call, and `hFile` must be null.
    unsafe { LoadLibraryExW(wide_nul.as_ptr(), std::ptr::null_mut(), flags) }
}

/// CUDA_PATH as a checked, normalized absolute path (never logged); `None` when unset or not acceptable.
fn checked_cuda_path() -> Option<String> {
    let raw = std::env::var_os("CUDA_PATH")?.into_string().ok()?;
    normalize_cuda_path(&raw)
}

/// Load the first of the toolkit DLLs in `candidates` (bare file names) that opens.
pub(super) fn dlopen_lib(candidates: &[&str]) -> Result<*mut c_void> {
    for name in candidates.iter().filter(|n| is_bare_dll_name(n)) {
        if let Some(wide) = to_wide_nul(name) {
            let h = load(&wide, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if !h.is_null() {
                return Ok(h);
            }
        }
    }
    let cuda_path = checked_cuda_path();
    if let Some(root) = &cuda_path {
        for name in candidates.iter().filter(|n| is_bare_dll_name(n)) {
            for full in cuda_path_candidates(root, name) {
                if let Some(wide) = to_wide_nul(&full) {
                    let h = load(
                        &wide,
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                    );
                    if !h.is_null() {
                        return Ok(h);
                    }
                }
            }
        }
    }
    let note = if cuda_path.is_none() && std::env::var_os("CUDA_PATH").is_some() {
        " CUDA_PATH is set but is not a plain local absolute path, so it was ignored."
    } else {
        ""
    };
    Err(CoreError::Backend(format!(
        "CUDA backend: failed to load any of {candidates:?} with LoadLibraryExW (put the CUDA 12 or 13 \
         runtime DLLs next to artificer.exe or install the CUDA toolkit and set CUDA_PATH to it, or \
         use `--backend cpu` / unset ARTIFICER_BACKEND).{note}"
    )))
}

/// Load the NVIDIA driver DLL from System32 only.
pub(super) fn dlopen_driver(candidates: &[&str]) -> Result<*mut c_void> {
    for name in candidates.iter().filter(|n| is_bare_dll_name(n)) {
        if let Some(wide) = to_wide_nul(name) {
            let h = load(&wide, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if !h.is_null() {
                return Ok(h);
            }
        }
    }
    Err(CoreError::Backend(format!(
        "CUDA backend: failed to load any of {candidates:?} from System32 (install or update the \
         NVIDIA driver, or use `--backend cpu` / unset ARTIFICER_BACKEND)"
    )))
}

pub(super) fn dlsym_required(handle: *mut c_void, name: &str) -> Result<*mut c_void> {
    let n = CString::new(name).map_err(|e| CoreError::Backend(e.to_string()))?;
    // SAFETY: `handle` is a live module handle and `n` is a NUL-terminated CString that outlives the
    // call.
    let p = unsafe { GetProcAddress(handle, n.as_ptr()) };
    if p.is_null() {
        return Err(CoreError::Backend(format!(
            "CUDA backend: missing symbol `{name}`"
        )));
    }
    Ok(p)
}

/// Like [`dlsym_required`], but a missing symbol is `None`.
pub(super) fn sym_optional(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
    let n = CString::new(name).ok()?;
    // SAFETY: as in [`dlsym_required`].
    let p = unsafe { GetProcAddress(handle, n.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(p)
    }
}
