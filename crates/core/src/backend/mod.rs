//! Pluggable compute backends (CPU default; optional CUDA; optional experimental Vulkan).
//!
//! Trait + [`CpuBackend`] + selection seam + device GEMV/GEMM in `cuda`
//! (feature `cuda`, cuBLAS via `dlopen`). Device attention lives in `cuda_attention`.
//! Forward/SSM dispatch hot matmul through [`Backend::matmul_vec`] (CPU or CUDA).

use std::fmt;

use gguf::TensorType;

use crate::error::{CoreError, Result};

// Library names and the CUDA_PATH check shared by the CUDA loaders; plain data, so its tests run on every OS.
mod dll_names;

#[cfg(all(feature = "cuda", not(any(target_os = "linux", target_os = "windows"))))]
compile_error!("Artificer's `cuda` feature is only supported on Linux and Windows");

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod cuda_attention;
#[cfg(feature = "cuda")]
pub mod cuda_forward;
#[cfg(feature = "cuda")]
pub mod cuda_hostops;
#[cfg(feature = "cuda")]
pub mod cuda_quant;
#[cfg(all(feature = "cuda", target_os = "windows"))]
mod cuda_win;

#[cfg(feature = "vulkan")]
pub mod vulkan;

/// Test-only: a GGUF for the model-backed unit tests at `$ARTIFICER_TEST_MODELS/<file>`. Prints a
/// skip message and returns `None` when the variable is unset/empty or the file is absent.
#[cfg(test)]
pub(crate) fn test_model(file: &str) -> Option<std::path::PathBuf> {
    const VAR: &str = "ARTIFICER_TEST_MODELS";
    let Some(dir) = std::env::var_os(VAR).filter(|d| !d.is_empty()) else {
        eprintln!("skip: {VAR} is unset or empty; set it to the directory holding {file}");
        return None;
    };
    let path = std::path::Path::new(&dir).join(file);
    if path.is_file() {
        Some(path)
    } else {
        eprintln!("skip: {file} not found in {VAR} ({})", path.display());
        None
    }
}

/// Which compute device to use for inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendKind {
    #[default]
    Cpu,
    Cuda,
    /// Experimental Vulkan compute backend (Phase 1); needs the vulkan Cargo feature.
    Vulkan,
    /// Pick the Vulkan backend when it is compiled in and a Vulkan 1.3 compute device is
    /// present, otherwise the CPU.
    Auto,
}

impl BackendKind {
    /// Parse `cpu` / `cuda` (case-insensitive). Empty → CPU.
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::Cuda),
            "vulkan" => Ok(Self::Vulkan),
            "auto" => Ok(Self::Auto),
            other => Err(CoreError::Backend(format!(
                "unknown backend `{other}` (expected `cpu`, `cuda`, `vulkan` or `auto`)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::Auto => "auto",
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Resolve backend from an optional CLI/API value, else `ARTIFICER_BACKEND`, else CPU.
pub fn resolve_backend_kind(cli: Option<&str>) -> Result<BackendKind> {
    if let Some(s) = cli {
        let t = s.trim();
        if !t.is_empty() {
            return BackendKind::parse(t);
        }
    }
    match std::env::var("ARTIFICER_BACKEND") {
        Ok(v) if !v.trim().is_empty() => BackendKind::parse(&v),
        _ => Ok(BackendKind::Cpu),
    }
}

/// `true` when this build includes the optional `cuda` Cargo feature.
pub const fn cuda_feature_enabled() -> bool {
    cfg!(feature = "cuda")
}

/// `true` when this build includes the optional `vulkan` Cargo feature.
pub const fn vulkan_feature_enabled() -> bool {
    cfg!(feature = "vulkan")
}

/// Compute backend: matmul (and later dequant / attention) over a device.
///
/// Besides [`Backend::matmul_vec`], the trait exposes the Phase 1 elementwise ops (F32
/// matrix-matrix product, RMSNorm, SiLU, gated SiLU, RoPE). Their default implementations run
/// the CPU reference code, so the CPU and CUDA backends behave exactly as before; the Vulkan
/// backend overrides them with compute shaders.
pub trait Backend: Send + Sync + std::fmt::Debug {
    fn kind(&self) -> BackendKind;

    fn name(&self) -> &'static str;

    /// `out[j] = sum_i W[i, j] * x[i]` (GGML `mul_mat` layout).
    fn matmul_vec(
        &self,
        weight: &[u8],
        ty: TensorType,
        k: usize,
        n: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()>;

    /// Matmul over a sub-slice of a larger tensor (one MoE expert of a 3-D
    /// `ffn_*_exps` tensor). CPU runs [`crate::quant::matmul_vec_no_repack`] so the
    /// pointer-keyed repack caches never see expert slices. MoE is experimental and CPU-only
    /// (CUDA refuses it with or without `--experimental-moe`), so the default (every other
    /// backend) refuses.
    fn matmul_vec_expert(
        &self,
        _weight: &[u8],
        _ty: TensorType,
        _k: usize,
        _n: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> Result<()> {
        Err(CoreError::Backend(format!(
            "MoE expert matmul is CPU-only (MoE is experimental); the {} backend does not \
             support it, with or without --experimental-moe (use --backend cpu --experimental-moe)",
            self.name()
        )))
    }

    /// Device / context setup. CPU is a no-op; CUDA creates stream + cuBLAS.
    fn init_device(&mut self) -> Result<()> {
        Ok(())
    }

    /// Check the device can hold `bytes` of weights before any upload (CPU: no-op).
    fn preflight_weights(&self, _bytes: u64) -> Result<()> {
        Ok(())
    }

    /// F32 matrix-matrix product over `rows` input rows:
    /// `out[r * n + j] = sum_i W[j * k + i] * x[r * k + i]`. Default: one CPU matvec per row.
    fn matmul_f32(
        &self,
        weight: &[u8],
        k: usize,
        n: usize,
        rows: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if x.len() < rows * k || out.len() < rows * n {
            return Err(CoreError::Shape(format!(
                "matmul: x {} < rows*k {}, or out {} < rows*n {}",
                x.len(),
                rows * k,
                out.len(),
                rows * n
            )));
        }
        for r in 0..rows {
            self.matmul_vec(
                weight,
                TensorType::F32,
                k,
                n,
                &x[r * k..(r + 1) * k],
                &mut out[r * n..(r + 1) * n],
            )?;
        }
        Ok(())
    }

    /// RMSNorm of `x` with `weight` into the first `x.len()` values of `out`; `gemma` selects
    /// the Gemma variant that scales by `(1 + weight)`.
    fn rmsnorm(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
        gemma: bool,
    ) -> Result<()> {
        if gemma {
            crate::ops::rmsnorm_gemma(x, weight, eps, out);
        } else {
            crate::ops::rmsnorm(x, weight, eps, out);
        }
        Ok(())
    }

    /// SiLU / Swish in place.
    fn silu_inplace(&self, x: &mut [f32]) -> Result<()> {
        crate::ops::silu_inplace(x);
        Ok(())
    }

    /// Gated SiLU in place: `gate[i] = silu(gate[i]) * up[i]`.
    fn silu_mul_inplace(&self, gate: &mut [f32], up: &[f32]) -> Result<()> {
        crate::ops::silu_inplace(gate);
        crate::ops::mul_inplace(gate, &up[..gate.len()]);
        Ok(())
    }

    /// Rotary position embedding for one token, NORM (interleaved pairs, optional frequency
    /// factors) or NEOX (half-split pairs).
    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        q_or_k: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        freq_base: f32,
        n_rot: usize,
        freq_factors: Option<&[f32]>,
        neox: bool,
    ) -> Result<()> {
        if neox {
            crate::ops::apply_rope_neox(q_or_k, n_heads, head_dim, pos, freq_base, n_rot);
        } else {
            crate::ops::apply_rope_ff(
                q_or_k,
                n_heads,
                head_dim,
                pos,
                freq_base,
                n_rot,
                freq_factors,
            );
        }
        Ok(())
    }

    /// Downcast to [`vulkan::VulkanBackend`] when this is the Vulkan backend.
    #[cfg(feature = "vulkan")]
    fn as_vulkan(&self) -> Option<&vulkan::VulkanBackend> {
        None
    }

    /// Downcast to [`cuda::CudaBackend`] when this is the CUDA backend.
    #[cfg(feature = "cuda")]
    fn as_cuda(&self) -> Option<&cuda::CudaBackend> {
        None
    }
}

/// Default CPU backend — thin adapter over existing [`crate::quant::matmul_vec`].
/// Does not alter SIMD / repack / pool behavior (CPU kernels unchanged).
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn matmul_vec(
        &self,
        weight: &[u8],
        ty: TensorType,
        k: usize,
        n: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        crate::quant::matmul_vec(weight, ty, k, n, x, out)
    }

    fn matmul_vec_expert(
        &self,
        weight: &[u8],
        ty: TensorType,
        k: usize,
        n: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        crate::quant::matmul_vec_no_repack(weight, ty, k, n, x, out)
    }
}

fn create_vulkan_backend() -> Result<Box<dyn Backend>> {
    if !vulkan_feature_enabled() {
        return Err(CoreError::Backend(
            "Vulkan backend requested but this binary was built without the `vulkan` feature; \
             rebuild with `cargo build -p artificer-cli --features vulkan` or use `--backend cpu`"
                .into(),
        ));
    }
    #[cfg(feature = "vulkan")]
    {
        let b = vulkan::VulkanBackend::try_new()?;
        Ok(Box::new(b))
    }
    #[cfg(not(feature = "vulkan"))]
    {
        unreachable!("vulkan_feature_enabled gated above");
    }
}

/// Build a backend for `kind`. CUDA requires `--features cuda` and a working device/cuBLAS.
/// Vulkan requires `--features vulkan` and a Vulkan 1.3 compute device; `Auto` uses Vulkan when
/// both are available and otherwise returns the CPU backend.
pub fn create_backend(kind: BackendKind) -> Result<Box<dyn Backend>> {
    match kind {
        BackendKind::Cpu => {
            let mut b = CpuBackend;
            b.init_device()?;
            Ok(Box::new(b))
        }
        BackendKind::Cuda => {
            if !cuda_feature_enabled() {
                return Err(CoreError::Backend(
                    "CUDA backend requested but this binary was built without the `cuda` feature; \
                     rebuild with `cargo build -p artificer-cli --features cuda` or use `--backend cpu` / `ARTIFICER_BACKEND=cpu`"
                        .into(),
                ));
            }
            #[cfg(feature = "cuda")]
            {
                let mut b = cuda::CudaBackend::try_new()?;
                b.init_device()?;
                Ok(Box::new(b))
            }
            #[cfg(not(feature = "cuda"))]
            {
                unreachable!("cuda_feature_enabled gated above");
            }
        }
        BackendKind::Vulkan => create_vulkan_backend(),
        BackendKind::Auto => {
            if vulkan_feature_enabled() {
                if let Ok(b) = create_vulkan_backend() {
                    return Ok(b);
                }
            }
            create_backend(BackendKind::Cpu)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_backend_kind() {
        assert_eq!(BackendKind::parse("cpu").unwrap(), BackendKind::Cpu);
        assert_eq!(BackendKind::parse("CPU").unwrap(), BackendKind::Cpu);
        assert_eq!(BackendKind::parse("cuda").unwrap(), BackendKind::Cuda);
        assert_eq!(BackendKind::parse("GPU").unwrap(), BackendKind::Cuda);
        assert!(BackendKind::parse("metal").is_err());
    }

    #[test]
    fn create_cpu_backend() {
        let b = create_backend(BackendKind::Cpu).unwrap();
        assert_eq!(b.kind(), BackendKind::Cpu);
        assert_eq!(b.name(), "cpu");
    }

    #[test]
    fn cuda_without_feature_errors() {
        let res = create_backend(BackendKind::Cuda);
        if !cuda_feature_enabled() {
            assert!(res.is_err(), "cuda must fail without `--features cuda`");
            let msg = res.err().unwrap().to_string();
            assert!(
                msg.contains("cuda") || msg.contains("CUDA"),
                "unexpected: {msg}"
            );
            assert!(
                msg.contains("feature") || msg.contains("rebuild"),
                "unexpected: {msg}"
            );
            return;
        }
        // Feature on: Ok when a device+libcudart are present; Err with a clear CUDA message otherwise.
        match res {
            Ok(b) => {
                assert_eq!(b.kind(), BackendKind::Cuda);
                assert_eq!(b.name(), "cuda");
            }
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("CUDA") || msg.contains("cuda") || msg.contains("libcudart"),
                    "unexpected: {msg}"
                );
            }
        }
    }

    #[test]
    fn cpu_matmul_delegates() {
        // 1x1 F32: W=[2], x=[3] → out=[6]
        let weight = 2.0f32.to_le_bytes();
        let x = [3.0f32];
        let mut out = [0.0f32];
        CpuBackend
            .matmul_vec(&weight, TensorType::F32, 1, 1, &x, &mut out)
            .unwrap();
        assert!((out[0] - 6.0).abs() < 1e-6);
    }
}
