//! Library names and the CUDA_PATH check for the CUDA loaders (`cuda` and `cuda_win`).
//!
//! Plain data and string logic with no OS calls, so the tests run on every OS and without the `cuda`
//! feature. The Linux lists are the loader's search order; they are listed here so a test can pin them.
//! The Windows lists hold bare file names only: the loader decides where to look, never the name.
//!
//! This module only holds names and string checks; the loaders live in `cuda.rs` (Linux) and `cuda_win.rs`
//! (Windows).

// Which of these a build uses depends on the OS and the `cuda` feature; the tests use all of them.
#![allow(dead_code)]

/// Linux search order for the CUDA runtime.
pub(super) const LINUX_CUDART: &[&str] = &[
    "libcudart.so.13",
    "libcudart.so.12",
    "libcudart.so.11",
    "libcudart.so",
    "/opt/cuda/lib64/libcudart.so.13",
    "/opt/cuda/lib64/libcudart.so",
    "/usr/local/cuda/lib64/libcudart.so",
];

/// Linux search order for cuBLAS.
pub(super) const LINUX_CUBLAS: &[&str] = &[
    "libcublas.so.13",
    "libcublas.so.12",
    "libcublas.so.11",
    "libcublas.so",
    "/opt/cuda/lib64/libcublas.so.13",
    "/opt/cuda/lib64/libcublas.so",
    "/usr/local/cuda/lib64/libcublas.so",
];

/// Linux search order for NVRTC.
pub(super) const LINUX_NVRTC: &[&str] = &[
    "libnvrtc.so.13",
    "libnvrtc.so.12",
    "libnvrtc.so",
    "/opt/cuda/lib64/libnvrtc.so.13",
    "/opt/cuda/lib64/libnvrtc.so",
    "/usr/local/cuda/lib64/libnvrtc.so",
];

/// Linux search order for the NVIDIA driver library.
pub(super) const LINUX_DRIVER: &[&str] = &[
    "libcuda.so.1",
    "libcuda.so",
    "/usr/lib/libcuda.so.1",
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
];

/// Windows toolkit DLL names (bare file names, newest first).
pub(super) const WINDOWS_CUDART: &[&str] = &["cudart64_13.dll", "cudart64_12.dll"];
pub(super) const WINDOWS_CUBLAS: &[&str] = &["cublas64_13.dll", "cublas64_12.dll"];
pub(super) const WINDOWS_NVRTC: &[&str] = &["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"];
/// Windows driver DLL. Loaded from System32 only (never from the application folder or CUDA_PATH).
pub(super) const WINDOWS_DRIVER: &[&str] = &["nvcuda.dll"];

/// Win32 `LoadLibraryExW` flags (values from `libloaderapi.h`).
/// The directory of the DLL being loaded is searched for its own dependencies. Absolute paths only.
pub(super) const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
/// Only System32.
pub(super) const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
/// The application folder, System32 and folders added with `AddDllDirectory`. Not the current
/// directory and not PATH.
pub(super) const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

/// `true` for a plain file name: non-empty, no path separator, no drive colon, no NUL.
pub(super) fn is_bare_dll_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['/', '\\', ':', '\0'])
}

/// NUL-terminated UTF-16 for a Win32 wide-string argument; `None` if `s` holds a NUL.
pub(super) fn to_wide_nul(s: &str) -> Option<Vec<u16>> {
    if s.contains('\0') {
        return None;
    }
    Some(s.encode_utf16().chain(std::iter::once(0)).collect())
}

/// Check a CUDA_PATH value and return it with `\` separators and no trailing separator, or `None` when
/// it is not a plain local absolute path. Accepted: `<drive>:\<folder>...` or `<drive>:/<folder>...`.
/// Rejected: empty values, NUL or control characters, relative and drive-relative paths, UNC, device
/// and `\\?\` paths, a bare drive root, empty, `.` or `..` segments (or segments made only of dots and
/// spaces), a ':' after the drive letter and the characters `<>"|?*`.
pub(super) fn normalize_cuda_path(raw: &str) -> Option<String> {
    let b = raw.as_bytes();
    if b.len() < 4 || raw.contains('\0') || raw.chars().any(char::is_control) {
        return None;
    }
    // Starts with `X:\` or `X:/`. This also rules out `\\...`, `//...`, `\\?\...`, `\\.\...`,
    // `\cuda` and `C:cuda`.
    if !(b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')) {
        return None;
    }
    let rest = &raw[3..];
    if rest.contains([':', '<', '>', '"', '|', '?', '*']) {
        return None;
    }
    let rest = rest.trim_end_matches(['/', '\\']);
    if rest.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(raw.len());
    out.push_str(&raw[..2]);
    for seg in rest.split(['/', '\\']) {
        // Empty (doubled separator), `.`, `..`, `...` and the like: Windows trims trailing dots and
        // spaces from a segment, so a segment of only those is never a real folder name.
        if seg.is_empty() || seg.chars().all(|c| c == '.' || c == ' ') {
            return None;
        }
        out.push('\\');
        out.push_str(seg);
    }
    Some(out)
}

/// The two places to look for a toolkit DLL under a checked CUDA_PATH (`normalize_cuda_path` output):
/// CUDA 13 keeps its DLLs in `bin\x64`, CUDA 12 in `bin`.
pub(super) fn cuda_path_candidates(root: &str, name: &str) -> [String; 2] {
    [
        format!("{root}\\bin\\x64\\{name}"),
        format!("{root}\\bin\\{name}"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_path_accepts_local_drive_paths() {
        for ok in [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0",
            "D:/cuda",
            r"c:\cuda\",
            "E:/NVIDIA/CUDA/v12.6/",
            r"C:\CUDA v12.6 (x64)",
        ] {
            assert!(normalize_cuda_path(ok).is_some(), "should accept {ok:?}");
        }
    }

    #[test]
    fn cuda_path_is_normalized_to_backslashes_without_trailing_separator() {
        assert_eq!(normalize_cuda_path("D:/cuda").as_deref(), Some(r"D:\cuda"));
        assert_eq!(
            normalize_cuda_path(r"C:\cuda\").as_deref(),
            Some(r"C:\cuda")
        );
        assert_eq!(
            normalize_cuda_path("E:/NVIDIA/CUDA/v12.6//").as_deref(),
            Some(r"E:\NVIDIA\CUDA\v12.6")
        );
        assert_eq!(
            normalize_cuda_path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0")
                .as_deref(),
            Some(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0")
        );
    }

    #[test]
    fn cuda_path_rejects_unc_network_and_device_paths() {
        for bad in [
            r"\\server\share",
            r"\\server\share\CUDA",
            r"\\?\UNC\server\share",
            r"\\?\C:\cuda",
            r"\\.\PhysicalDrive0",
            r"\\.\C:\cuda",
            "//server/share",
            "//?/C:/cuda",
            r"\/server/share",
        ] {
            assert!(normalize_cuda_path(bad).is_none(), "should reject {bad:?}");
        }
    }

    #[test]
    fn cuda_path_rejects_relative_and_drive_relative_paths() {
        for bad in [
            "cuda",
            r".\cuda",
            "./cuda",
            r"\cuda",
            "/cuda",
            r"bin\x64",
            "C:cuda",
            r"C:",
            r"C:\",
            "C:/",
            r"C:\\",
            "1:\\cuda",
            "/usr/local/cuda",
            "~/cuda",
        ] {
            assert!(normalize_cuda_path(bad).is_none(), "should reject {bad:?}");
        }
    }

    #[test]
    fn cuda_path_rejects_parent_and_dot_segments_with_either_separator() {
        for bad in [
            r"C:\cuda\..\evil",
            r"C:\cuda/..",
            "C:/cuda/../evil",
            r"C:\..\cuda",
            r"C:\cuda\..",
            r"C:\cuda\.\bin",
            r"C:\cuda\...\bin",
            r"C:\cuda\.. \bin",
            r"C:\cuda\bin\x64\..\..\..\evil",
            r"C:\cuda\\bin",
            "C:/cuda//bin",
        ] {
            assert!(normalize_cuda_path(bad).is_none(), "should reject {bad:?}");
        }
        // Dots inside a folder name are fine.
        assert!(normalize_cuda_path(r"C:\CUDA\v13.0").is_some());
        assert!(normalize_cuda_path(r"C:\my..cuda").is_some());
    }

    #[test]
    fn cuda_path_rejects_empty_nul_and_control_characters() {
        for bad in [
            "",
            " ",
            "C:\\cuda\0",
            "C:\\cu\0da",
            "\0",
            "C:\\cuda\n",
            "C:\\cu\tda",
            "C:\\cuda\r\n",
        ] {
            assert!(normalize_cuda_path(bad).is_none(), "should reject {bad:?}");
        }
    }

    #[test]
    fn cuda_path_rejects_streams_wildcards_and_illegal_characters() {
        for bad in [
            r"C:\cuda:stream",
            r"C:\cuda\bin:x",
            r"C:\cu*da",
            r"C:\cuda?",
            r"C:\cu<da",
            r"C:\cuda>",
            "C:\\cu\"da",
            r"C:\cu|da",
        ] {
            assert!(normalize_cuda_path(bad).is_none(), "should reject {bad:?}");
        }
    }

    #[test]
    fn cuda_path_candidates_cover_bin_x64_then_bin() {
        let root = normalize_cuda_path("D:/cuda/v13.0/").unwrap();
        assert_eq!(
            cuda_path_candidates(&root, "cudart64_13.dll"),
            [
                r"D:\cuda\v13.0\bin\x64\cudart64_13.dll".to_string(),
                r"D:\cuda\v13.0\bin\cudart64_13.dll".to_string(),
            ]
        );
    }

    #[test]
    fn windows_candidate_lists_are_exact_and_bare() {
        assert_eq!(WINDOWS_CUDART, ["cudart64_13.dll", "cudart64_12.dll"]);
        assert_eq!(WINDOWS_CUBLAS, ["cublas64_13.dll", "cublas64_12.dll"]);
        assert_eq!(WINDOWS_NVRTC, ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"]);
        assert_eq!(WINDOWS_DRIVER, ["nvcuda.dll"]);
        for list in [
            WINDOWS_CUDART,
            WINDOWS_CUBLAS,
            WINDOWS_NVRTC,
            WINDOWS_DRIVER,
        ] {
            assert!(!list.is_empty());
            for name in list {
                assert!(is_bare_dll_name(name), "not a bare file name: {name:?}");
                assert!(
                    !name.contains(['/', '\\', ':']),
                    "path character in {name:?}"
                );
                assert!(name.ends_with(".dll"), "{name:?}");
            }
        }
    }

    #[test]
    fn is_bare_dll_name_rejects_paths() {
        for bad in [
            "",
            r"C:\Windows\System32\nvcuda.dll",
            r"..\nvcuda.dll",
            r".\nvcuda.dll",
            "dir/nvcuda.dll",
            "C:nvcuda.dll",
            "nvcuda.dll\0",
            r"\\server\share\nvcuda.dll",
        ] {
            assert!(!is_bare_dll_name(bad), "should reject {bad:?}");
        }
        assert!(is_bare_dll_name("nvcuda.dll"));
    }

    #[test]
    fn to_wide_nul_is_nul_terminated_utf16_and_refuses_embedded_nul() {
        assert_eq!(
            to_wide_nul("a.dll").unwrap(),
            vec![
                b'a' as u16,
                b'.' as u16,
                b'd' as u16,
                b'l' as u16,
                b'l' as u16,
                0
            ]
        );
        assert_eq!(to_wide_nul("").unwrap(), vec![0]);
        assert!(to_wide_nul("a\0b").is_none());
    }

    #[test]
    fn load_library_flag_values_match_win32() {
        assert_eq!(LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, 0x100);
        assert_eq!(LOAD_LIBRARY_SEARCH_SYSTEM32, 0x800);
        assert_eq!(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, 0x1000);
    }

    #[test]
    fn linux_candidate_lists_and_order_are_unchanged() {
        assert_eq!(
            LINUX_CUDART,
            [
                "libcudart.so.13",
                "libcudart.so.12",
                "libcudart.so.11",
                "libcudart.so",
                "/opt/cuda/lib64/libcudart.so.13",
                "/opt/cuda/lib64/libcudart.so",
                "/usr/local/cuda/lib64/libcudart.so",
            ]
        );
        assert_eq!(
            LINUX_CUBLAS,
            [
                "libcublas.so.13",
                "libcublas.so.12",
                "libcublas.so.11",
                "libcublas.so",
                "/opt/cuda/lib64/libcublas.so.13",
                "/opt/cuda/lib64/libcublas.so",
                "/usr/local/cuda/lib64/libcublas.so",
            ]
        );
        assert_eq!(
            LINUX_NVRTC,
            [
                "libnvrtc.so.13",
                "libnvrtc.so.12",
                "libnvrtc.so",
                "/opt/cuda/lib64/libnvrtc.so.13",
                "/opt/cuda/lib64/libnvrtc.so",
                "/usr/local/cuda/lib64/libnvrtc.so",
            ]
        );
        assert_eq!(
            LINUX_DRIVER,
            [
                "libcuda.so.1",
                "libcuda.so",
                "/usr/lib/libcuda.so.1",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            ]
        );
    }
}
