//! Experimental Vulkan compute backend: native Vulkan 1.3 compute through ash.
//!
//! The Vulkan loader (libvulkan.so.1, vulkan-1.dll, or libvulkan.dylib) is opened at run time
//! with ash::Entry::load(), so a build with the vulkan feature still starts on a machine
//! without Vulkan; it just reports that the backend is unavailable.
//!
//! Single operations run one per submission: inputs are copied through a host-visible staging
//! buffer into device-local storage buffers, the compute shader runs, and the result is copied
//! back through staging. Weights are uploaded once and kept in device-local memory. Supported
//! dense layers instead run attention and the feed-forward block as one submission, with the
//! KV cache kept in device buffers (see `resident`). Tensor types without a Vulkan kernel
//! and MoE expert matmuls run on the CPU reference path.

mod resident;
mod verify;
pub use resident::{weight_type_supported, KvMirror, ResidentLayer, ResidentRope};

use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::sync::{Mutex, MutexGuard};

use ash::vk;
use gguf::TensorType;

use super::{Backend, BackendKind, CpuBackend};
use crate::error::{CoreError, Result};

pub(super) const WORKGROUP_ROWS: u32 = 64;
pub(super) const WORKGROUP_ELEMS: u32 = 256;

fn vk_err(what: &str, e: vk::Result) -> CoreError {
    CoreError::Backend(format!("Vulkan backend: {what} failed ({e:?})"))
}

fn unavailable(reason: impl std::fmt::Display) -> CoreError {
    CoreError::Backend(format!(
        "Vulkan backend requested but unavailable: {reason}. Use --backend cpu, or --backend auto to fall back to the CPU automatically"
    ))
}

/// Properties of the device the Vulkan backend runs on.
#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub name: String,
    /// Device Vulkan API version as major.minor.patch.
    pub api_version: String,
    pub device_type: String,
    pub subgroup_size: u32,
    /// VK_KHR_cooperative_matrix is advertised (a later phase uses it for batched prefill).
    pub cooperative_matrix: bool,
}

impl std::fmt::Display for VulkanDeviceInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "device=\"{}\" type={} vulkan={} subgroup_size={} cooperative_matrix={}",
            self.name,
            self.device_type,
            self.api_version,
            self.subgroup_size,
            if self.cooperative_matrix { "yes" } else { "no" }
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Kernel {
    MatvecF32,
    MatmulF32,
    MatvecF16,
    MatmulF16,
    MatvecQ8_0,
    MatvecQ4K,
    MatvecQ6K,
    MatvecQ4_0,
    MatvecQ4_1,
    MatvecQ5_0,
    MatvecQ5_1,
    MatvecQ2K,
    MatvecQ3K,
    MatvecQ5K,
    MatmulQ8_0,
    MatmulQ4K,
    MatmulQ6K,
    MatmulQ4_0,
    MatmulQ4_1,
    MatmulQ5_0,
    MatmulQ5_1,
    MatmulQ2K,
    MatmulQ3K,
    MatmulQ5K,
    RmsNorm,
    Silu,
    SiluMul,
    Rope,
    Add,
    F32ToF16,
    MatmulCoopF16,
    CopyRow,
    AttnScores,
    SoftmaxRows,
    AttnValues,
    Scale,
    RopeRows,
    QuantToF16,
    PackRows,
}

impl Kernel {
    const ALL: [Kernel; 39] = [
        Kernel::MatvecF32,
        Kernel::MatmulF32,
        Kernel::MatvecF16,
        Kernel::MatmulF16,
        Kernel::MatvecQ8_0,
        Kernel::MatvecQ4K,
        Kernel::MatvecQ6K,
        Kernel::MatvecQ4_0,
        Kernel::MatvecQ4_1,
        Kernel::MatvecQ5_0,
        Kernel::MatvecQ5_1,
        Kernel::MatvecQ2K,
        Kernel::MatvecQ3K,
        Kernel::MatvecQ5K,
        Kernel::MatmulQ8_0,
        Kernel::MatmulQ4K,
        Kernel::MatmulQ6K,
        Kernel::MatmulQ4_0,
        Kernel::MatmulQ4_1,
        Kernel::MatmulQ5_0,
        Kernel::MatmulQ5_1,
        Kernel::MatmulQ2K,
        Kernel::MatmulQ3K,
        Kernel::MatmulQ5K,
        Kernel::RmsNorm,
        Kernel::Silu,
        Kernel::SiluMul,
        Kernel::Rope,
        Kernel::Add,
        Kernel::F32ToF16,
        Kernel::MatmulCoopF16,
        Kernel::CopyRow,
        Kernel::AttnScores,
        Kernel::SoftmaxRows,
        Kernel::AttnValues,
        Kernel::Scale,
        Kernel::RopeRows,
        Kernel::QuantToF16,
        Kernel::PackRows,
    ];

    /// Cooperative-matrix kernels are built only when the device supports them.
    fn optional(self) -> bool {
        matches!(self, Kernel::F32ToF16 | Kernel::MatmulCoopF16)
    }

    fn spirv(self) -> &'static [u8] {
        match self {
            Kernel::MatvecF32 => include_bytes!("shaders/matvec_f32.spv"),
            Kernel::MatmulF32 => include_bytes!("shaders/matmul_f32.spv"),
            Kernel::MatvecF16 => include_bytes!("shaders/matvec_f16.spv"),
            Kernel::MatmulF16 => include_bytes!("shaders/matmul_f16.spv"),
            Kernel::MatvecQ8_0 => include_bytes!("shaders/matvec_q8_0.spv"),
            Kernel::MatvecQ4K => include_bytes!("shaders/matvec_q4_k.spv"),
            Kernel::MatvecQ6K => include_bytes!("shaders/matvec_q6_k.spv"),
            Kernel::MatvecQ4_0 => include_bytes!("shaders/matvec_q4_0.spv"),
            Kernel::MatvecQ4_1 => include_bytes!("shaders/matvec_q4_1.spv"),
            Kernel::MatvecQ5_0 => include_bytes!("shaders/matvec_q5_0.spv"),
            Kernel::MatvecQ5_1 => include_bytes!("shaders/matvec_q5_1.spv"),
            Kernel::MatvecQ2K => include_bytes!("shaders/matvec_q2_k.spv"),
            Kernel::MatvecQ3K => include_bytes!("shaders/matvec_q3_k.spv"),
            Kernel::MatvecQ5K => include_bytes!("shaders/matvec_q5_k.spv"),
            Kernel::MatmulQ8_0 => include_bytes!("shaders/matmul_q8_0.spv"),
            Kernel::MatmulQ4K => include_bytes!("shaders/matmul_q4_k.spv"),
            Kernel::MatmulQ6K => include_bytes!("shaders/matmul_q6_k.spv"),
            Kernel::MatmulQ4_0 => include_bytes!("shaders/matmul_q4_0.spv"),
            Kernel::MatmulQ4_1 => include_bytes!("shaders/matmul_q4_1.spv"),
            Kernel::MatmulQ5_0 => include_bytes!("shaders/matmul_q5_0.spv"),
            Kernel::MatmulQ5_1 => include_bytes!("shaders/matmul_q5_1.spv"),
            Kernel::MatmulQ2K => include_bytes!("shaders/matmul_q2_k.spv"),
            Kernel::MatmulQ3K => include_bytes!("shaders/matmul_q3_k.spv"),
            Kernel::MatmulQ5K => include_bytes!("shaders/matmul_q5_k.spv"),
            Kernel::RmsNorm => include_bytes!("shaders/rmsnorm.spv"),
            Kernel::Silu => include_bytes!("shaders/silu.spv"),
            Kernel::SiluMul => include_bytes!("shaders/silu_mul.spv"),
            Kernel::Rope => include_bytes!("shaders/rope.spv"),
            Kernel::Add => include_bytes!("shaders/add.spv"),
            Kernel::F32ToF16 => include_bytes!("shaders/f32_to_f16.spv"),
            Kernel::MatmulCoopF16 => include_bytes!("shaders/matmul_coop_f16.spv"),
            Kernel::CopyRow => include_bytes!("shaders/copy_row.spv"),
            Kernel::AttnScores => include_bytes!("shaders/attn_scores.spv"),
            Kernel::SoftmaxRows => include_bytes!("shaders/softmax_rows.spv"),
            Kernel::AttnValues => include_bytes!("shaders/attn_values.spv"),
            Kernel::Scale => include_bytes!("shaders/scale.spv"),
            Kernel::RopeRows => include_bytes!("shaders/rope_rows.spv"),
            Kernel::QuantToF16 => include_bytes!("shaders/quant_to_f16.spv"),
            Kernel::PackRows => include_bytes!("shaders/pack_rows.spv"),
        }
    }

    fn bindings(self) -> u32 {
        match self {
            Kernel::Silu | Kernel::SoftmaxRows | Kernel::Scale => 1,
            Kernel::SiluMul
            | Kernel::Rope
            | Kernel::Add
            | Kernel::F32ToF16
            | Kernel::QuantToF16
            | Kernel::PackRows
            | Kernel::CopyRow
            | Kernel::RopeRows => 2,
            _ => 3,
        }
    }

    fn push_bytes(self) -> u32 {
        match self {
            Kernel::MatvecF32
            | Kernel::MatvecQ8_0
            | Kernel::MatvecQ4K
            | Kernel::MatvecQ6K
            | Kernel::MatvecQ4_0
            | Kernel::MatvecQ4_1
            | Kernel::MatvecQ5_0
            | Kernel::MatvecQ5_1
            | Kernel::MatvecQ2K
            | Kernel::MatvecQ3K
            | Kernel::MatvecQ5K => 8,
            Kernel::MatvecF16 => 12,
            Kernel::MatmulF32
            | Kernel::MatmulQ8_0
            | Kernel::MatmulQ4K
            | Kernel::MatmulQ6K
            | Kernel::MatmulQ4_0
            | Kernel::MatmulQ4_1
            | Kernel::MatmulQ5_0
            | Kernel::MatmulQ5_1
            | Kernel::MatmulQ2K
            | Kernel::MatmulQ3K
            | Kernel::MatmulQ5K
            | Kernel::MatmulCoopF16 => 12,
            Kernel::MatmulF16 | Kernel::F32ToF16 => 16,
            Kernel::RmsNorm => 16,
            Kernel::Silu | Kernel::SiluMul | Kernel::Add => 4,
            Kernel::Scale => 8,
            Kernel::CopyRow | Kernel::PackRows => 12,
            Kernel::SoftmaxRows => 16,
            Kernel::AttnValues => 28,
            Kernel::Rope => 28,
            Kernel::RopeRows => 32,
            Kernel::QuantToF16 => 20,
            Kernel::AttnScores => 36,
        }
    }
}

struct Pipeline {
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pipeline: vk::Pipeline,
}

/// A device buffer plus its memory.
pub(super) struct Buf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
}

/// Host-visible, persistently mapped staging buffer.
struct Staging {
    buf: Buf,
    ptr: *mut u8,
    coherent: bool,
}

// SAFETY: the pointer is only dereferenced while the owning context is locked.
unsafe impl Send for Staging {}

struct CachedWeight {
    buf: Buf,
    /// Copy of the uploaded bytes, compared on every use so a reused address with new
    /// contents (a different model loaded at the same address) is uploaded again.
    bytes: Vec<u8>,
}

struct Ctx {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    descriptor_pool: vk::DescriptorPool,
    pipelines: HashMap<Kernel, Pipeline>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    staging_up: Option<Staging>,
    staging_down: Option<Staging>,
    scratch: Vec<Option<Buf>>,
    weights: HashMap<(usize, usize, u8), CachedWeight>,
    info: VulkanDeviceInfo,
    /// Cooperative-matrix pipelines are built and usable.
    cooperative_matrix: bool,
    /// Number of graph submissions recorded so far (tests).
    graph_submits: u64,
    /// Device copy of the KV cache for the resident layer path.
    kv: Option<resident::DeviceKv>,
    /// Cooperative-matrix products recorded by resident layer submissions.
    resident_coop_products: u64,
    /// Device limit on workgroup counts per dispatch axis.
    max_groups: [u32; 3],
    /// Set after a fence timeout or device loss; the context is not used again.
    poisoned: bool,
}

// SAFETY: all access to the context goes through the backend's mutex.
unsafe impl Send for Ctx {}

fn cstr_to_string(s: &[c_char]) -> String {
    // SAFETY: Vulkan property strings are NUL-terminated within the fixed array.
    unsafe { CStr::from_ptr(s.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn device_type_name(t: vk::PhysicalDeviceType) -> &'static str {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
        vk::PhysicalDeviceType::CPU => "cpu",
        _ => "other",
    }
}

fn device_rank(t: vk::PhysicalDeviceType) -> u8 {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 4,
        _ => 3,
    }
}

fn version_string(v: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(v),
        vk::api_version_minor(v),
        vk::api_version_patch(v)
    )
}

impl Ctx {
    fn new() -> Result<Self> {
        // SAFETY: loading the Vulkan loader library; failure is reported, not fatal.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| unavailable(format!("the Vulkan loader could not be opened ({e})")))?;

        // SAFETY: entry is loaded.
        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_0);
        if loader_version < vk::API_VERSION_1_1 {
            return Err(unavailable(format!(
                "the Vulkan loader supports only Vulkan {} (1.1 or newer is needed to query devices)",
                version_string(loader_version)
            )));
        }

        let app = vk::ApplicationInfo::default()
            .application_name(c"artificer")
            .api_version(vk::API_VERSION_1_3);
        let create = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: create info is valid for the duration of the call.
        let instance = unsafe { entry.create_instance(&create, None) }
            .map_err(|e| unavailable(format!("could not create a Vulkan instance ({e:?})")))?;

        Self::pick_and_create(entry, instance)
    }

    fn pick_and_create(entry: ash::Entry, instance: ash::Instance) -> Result<Self> {
        // SAFETY: instance is valid.
        let devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(d) => d,
            Err(e) => {
                // SAFETY: no device objects were created.
                unsafe { instance.destroy_instance(None) };
                return Err(unavailable(format!(
                    "could not list Vulkan devices ({e:?})"
                )));
            }
        };

        let mut best: Option<(u8, vk::PhysicalDevice, u32, VulkanDeviceInfo)> = None;
        let mut seen: Vec<String> = Vec::new();
        for pd in devices {
            // SAFETY: pd comes from this instance.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = cstr_to_string(&props.device_name);
            if props.api_version < vk::API_VERSION_1_3 {
                seen.push(format!(
                    "{name} (Vulkan {})",
                    version_string(props.api_version)
                ));
                continue;
            }
            // SAFETY: pd comes from this instance.
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(qf) = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && f.queue_count > 0)
            else {
                seen.push(format!("{name} (no compute queue)"));
                continue;
            };
            let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk13);
            // SAFETY: pd comes from this instance; feature chain is valid.
            unsafe { instance.get_physical_device_features2(pd, &mut feats) };
            if vk13.synchronization2 == 0 {
                seen.push(format!("{name} (no synchronization2)"));
                continue;
            }
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
            // SAFETY: pd comes from this instance; property chain is valid.
            unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
            // SAFETY: pd comes from this instance.
            let exts =
                unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
            let cooperative_matrix = exts
                .iter()
                .any(|e| cstr_to_string(&e.extension_name) == "VK_KHR_cooperative_matrix");
            let info = VulkanDeviceInfo {
                name,
                api_version: version_string(props.api_version),
                device_type: device_type_name(props.device_type).to_owned(),
                subgroup_size: subgroup.subgroup_size,
                cooperative_matrix,
            };
            let rank = device_rank(props.device_type);
            if best.as_ref().is_none_or(|(r, ..)| rank < *r) {
                best = Some((rank, pd, qf as u32, info));
            }
        }

        let Some((_, physical, queue_family, info)) = best else {
            // SAFETY: no device objects were created.
            unsafe { instance.destroy_instance(None) };
            return Err(unavailable(if seen.is_empty() {
                "no Vulkan device found".to_owned()
            } else {
                format!(
                    "no Vulkan 1.3 device with a compute queue found (seen: {})",
                    seen.join(", ")
                )
            }));
        };

        let prio = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&prio)];
        // Cooperative-matrix batched products need the extension, the cooperativeMatrix
        // feature, shaderFloat16, and a subgroup-scoped 16x16x16 F16 x F16 -> F32 configuration
        // whose workgroup is exactly one subgroup. The workgroup size is specialized to the
        // subgroup size, so any subgroup size works. When the subgroup size is not 32, the
        // pipeline pins the subgroup size with subgroup size control; without that feature the
        // scalar kernels are used instead.
        let subgroup_control = subgroup_size_control_supported(&instance, physical);
        let coop_env = env_switch_enabled(std::env::var("ARTIFICER_VULKAN_COOP").ok().as_deref());
        let want_coop = coop_env
            && info.cooperative_matrix
            && info.subgroup_size > 0
            && (info.subgroup_size == 32 || subgroup_control)
            && coop_config_supported(&entry, &instance, physical);
        let pin_subgroup = want_coop && info.subgroup_size != 32;
        let ext_names = [ash::khr::cooperative_matrix::NAME.as_ptr()];
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .subgroup_size_control(pin_subgroup);
        let mut coop_feature =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut f16_feature =
            vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
        let device = if want_coop {
            let info_coop = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_info)
                .enabled_extension_names(&ext_names)
                .push_next(&mut vk13)
                .push_next(&mut coop_feature)
                .push_next(&mut f16_feature);
            // SAFETY: physical device and create info are valid.
            unsafe { instance.create_device(physical, &info_coop, None) }.ok()
        } else {
            None
        };
        let cooperative_matrix = device.is_some();
        let device = match device {
            Some(d) => Ok(d),
            None => {
                let mut vk13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
                let device_info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queue_info)
                    .push_next(&mut vk13);
                // SAFETY: physical device and create info are valid.
                unsafe { instance.create_device(physical, &device_info, None) }
            }
        };
        let device = match device {
            Ok(d) => d,
            Err(e) => {
                // SAFETY: no device objects were created.
                unsafe { instance.destroy_instance(None) };
                return Err(unavailable(format!(
                    "could not create a logical device on {} ({e:?})",
                    info.name
                )));
            }
        };

        let mut ctx = Ctx {
            _entry: entry,
            instance,
            device,
            physical,
            queue: vk::Queue::null(),
            queue_family,
            command_pool: vk::CommandPool::null(),
            command_buffer: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            pipelines: HashMap::new(),
            mem_props: vk::PhysicalDeviceMemoryProperties::default(),
            staging_up: None,
            staging_down: None,
            scratch: (0..24).map(|_| None).collect(),
            weights: HashMap::new(),
            info,
            cooperative_matrix,
            graph_submits: 0,
            kv: None,
            resident_coop_products: 0,
            max_groups: [0; 3],
            poisoned: false,
        };
        if let Err(e) = ctx.setup() {
            ctx.destroy();
            return Err(e);
        }
        tracing::info!("experimental Vulkan compute backend: {}", ctx.info);
        eprintln!(
            "artificer: experimental Vulkan compute backend: {}",
            ctx.info
        );
        Ok(ctx)
    }

    fn setup(&mut self) -> Result<()> {
        let d = &self.device;
        // SAFETY: handles below are created on this device and stored for destruction.
        unsafe {
            self.queue = d.get_device_queue(self.queue_family, 0);
            self.mem_props = self
                .instance
                .get_physical_device_memory_properties(self.physical);
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(self.queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            // SAFETY: physical device belongs to this instance.
            let limits = self
                .instance
                .get_physical_device_properties(self.physical)
                .limits;
            self.max_groups = limits.max_compute_work_group_count;
            self.command_pool = d
                .create_command_pool(&pool_info, None)
                .map_err(|e| vk_err("create command pool", e))?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            self.command_buffer = d
                .allocate_command_buffers(&alloc)
                .map_err(|e| vk_err("allocate command buffer", e))?[0];
            self.fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| vk_err("create fence", e))?;
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 384,
            }];
            let dp = vk::DescriptorPoolCreateInfo::default()
                .max_sets(128)
                .pool_sizes(&sizes);
            self.descriptor_pool = d
                .create_descriptor_pool(&dp, None)
                .map_err(|e| vk_err("create descriptor pool", e))?;
            for k in Kernel::ALL {
                if k.optional() && !self.cooperative_matrix {
                    continue;
                }
                match self.build_pipeline(k) {
                    Ok(p) => {
                        self.pipelines.insert(k, p);
                    }
                    // A driver that advertises cooperative matrices may still reject this
                    // shader; the scalar kernels stay available.
                    Err(_) if k.optional() => {
                        self.cooperative_matrix = false;
                    }
                    Err(e) => return Err(e),
                }
            }
            if !self.pipelines.contains_key(&Kernel::MatmulCoopF16)
                || !self.pipelines.contains_key(&Kernel::F32ToF16)
            {
                self.cooperative_matrix = false;
            }
        }
        Ok(())
    }

    unsafe fn build_pipeline(&self, k: Kernel) -> Result<Pipeline> {
        let d = &self.device;
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..k.bindings())
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(|e| vk_err("create descriptor set layout", e))?;
        let set_layouts = [set_layout];
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: k.push_bytes(),
        }];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| vk_err("create pipeline layout", e))?;
        let bytes = k.spirv();
        if !bytes.len().is_multiple_of(4) {
            return Err(CoreError::Backend(
                "Vulkan backend: embedded SPIR-V length is not a multiple of 4".into(),
            ));
        }
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| vk_err("create shader module", e))?;
        let local_size = self.info.subgroup_size.to_le_bytes();
        let spec_entries = [vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: 4,
        }];
        let spec = vk::SpecializationInfo::default()
            .map_entries(&spec_entries)
            .data(&local_size);
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(self.info.subgroup_size);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if k == Kernel::MatmulCoopF16 {
            stage = stage.specialization_info(&spec);
            if self.info.subgroup_size != 32 {
                stage = stage.push_next(&mut required);
            }
        }
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let result = d.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
        d.destroy_shader_module(module, None);
        let pipeline = result.map_err(|(_, e)| vk_err("create compute pipeline", e))?[0];
        Ok(Pipeline {
            layout,
            set_layout,
            pipeline,
        })
    }

    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(flags)
        })
    }

    pub(super) fn create_buf(
        &self,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        host: bool,
    ) -> Result<(Buf, bool)> {
        let size = size.max(4);
        let d = &self.device;
        // SAFETY: valid device; buffers are destroyed with their memory.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(|e| vk_err("create buffer", e))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let host_flags =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let picked = if host {
                match self.memory_type(req.memory_type_bits, host_flags) {
                    Some(t) => Some((t, true)),
                    None => self
                        .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE)
                        .map(|t| (t, false)),
                }
            } else {
                self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .or_else(|| {
                        self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty())
                    })
                    .map(|t| (t, false))
            };
            let Some((ty, coherent)) = picked else {
                d.destroy_buffer(buffer, None);
                return Err(CoreError::Backend(
                    "Vulkan backend: no suitable memory type".into(),
                ));
            };
            let memory = match d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    return Err(vk_err("allocate memory", e));
                }
            };
            if let Err(e) = d.bind_buffer_memory(buffer, memory, 0) {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
                return Err(vk_err("bind buffer memory", e));
            }
            Ok((
                Buf {
                    buffer,
                    memory,
                    size,
                },
                coherent,
            ))
        }
    }

    pub(super) fn destroy_buf(&self, b: Buf) {
        // SAFETY: buffers are idle (every submission is waited on) and owned by this context.
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    fn staging(&mut self, up: bool, size: vk::DeviceSize) -> Result<()> {
        let need = size.max(4);
        let slot = if up {
            &self.staging_up
        } else {
            &self.staging_down
        };
        if slot.as_ref().is_some_and(|s| s.buf.size >= need) {
            return Ok(());
        }
        let usage = if up {
            vk::BufferUsageFlags::TRANSFER_SRC
        } else {
            vk::BufferUsageFlags::TRANSFER_DST
        };
        let (buf, coherent) = self.create_buf(need, usage, true)?;
        // SAFETY: host-visible memory, mapped for the life of the staging buffer.
        let ptr = unsafe {
            self.device
                .map_memory(buf.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        };
        let ptr = match ptr {
            Ok(p) => p as *mut u8,
            Err(e) => {
                self.destroy_buf(buf);
                return Err(vk_err("map staging memory", e));
            }
        };
        let new = Some(Staging { buf, ptr, coherent });
        let old = if up {
            std::mem::replace(&mut self.staging_up, new)
        } else {
            std::mem::replace(&mut self.staging_down, new)
        };
        if let Some(s) = old {
            // SAFETY: mapped memory is unmapped before it is freed.
            unsafe { self.device.unmap_memory(s.buf.memory) };
            self.destroy_buf(s.buf);
        }
        Ok(())
    }

    pub(super) fn scratch_ensure(
        &mut self,
        idx: usize,
        size: vk::DeviceSize,
    ) -> Result<vk::Buffer> {
        let need = size.max(4);
        if self.scratch[idx].as_ref().is_none_or(|b| b.size < need) {
            let (b, _) = self.create_buf(
                need,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            if let Some(old) = self.scratch[idx].replace(b) {
                self.destroy_buf(old);
            }
        }
        Ok(self.scratch[idx]
            .as_ref()
            .expect("scratch allocated")
            .buffer)
    }

    /// Device-local copy of the weight bytes, uploaded on first use.
    pub(super) fn weight(&mut self, bytes: &[u8], ty: TensorType) -> Result<vk::Buffer> {
        let key = (bytes.as_ptr() as usize, bytes.len(), ty as u8);
        if let Some(c) = self.weights.get(&key) {
            if c.bytes == bytes {
                return Ok(c.buf.buffer);
            }
        }
        if let Some(old) = self.weights.remove(&key) {
            self.destroy_buf(old.buf);
        }
        let (buf, _) = self.create_buf(
            bytes.len().next_multiple_of(4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        // Pad to a whole number of 32-bit words: the shaders read weights as words, and a
        // tensor whose byte length is not a multiple of 4 (Q6_K rows are 210 bytes) would
        // otherwise read past the end of the buffer.
        let mut padded = bytes.to_vec();
        padded.resize(bytes.len().next_multiple_of(4), 0);
        if let Err(e) = self.upload_to(buf.buffer, &padded) {
            self.destroy_buf(buf);
            return Err(e);
        }
        let handle = buf.buffer;
        self.weights.insert(
            key,
            CachedWeight {
                buf,
                bytes: bytes.to_vec(),
            },
        );
        Ok(handle)
    }

    fn upload_to(&mut self, dst: vk::Buffer, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.staging(true, bytes.len() as u64)?;
        let st = self.staging_up.as_ref().expect("staging");
        // SAFETY: staging is mapped and at least bytes.len() large.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), st.ptr, bytes.len()) };
        if !st.coherent {
            let range = [vk::MappedMemoryRange::default()
                .memory(st.buf.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: memory is mapped.
            unsafe { self.device.flush_mapped_memory_ranges(&range) }
                .map_err(|e| vk_err("flush staging memory", e))?;
        }
        let src = st.buf.buffer;
        let len = bytes.len() as u64;
        self.submit(|d, cb| {
            let region = [vk::BufferCopy::default().size(len)];
            // SAFETY: both buffers are at least len bytes.
            unsafe { d.cmd_copy_buffer(cb, src, dst, &region) };
        })
    }

    fn download_from(&mut self, src: vk::Buffer, out: &mut [u8]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let len = out.len() as u64;
        self.staging(false, len)?;
        let dst = self.staging_down.as_ref().expect("staging").buf.buffer;
        self.submit(|d, cb| {
            let region = [vk::BufferCopy::default().size(len)];
            // SAFETY: both buffers are at least len bytes.
            unsafe { d.cmd_copy_buffer(cb, src, dst, &region) };
        })?;
        let st = self.staging_down.as_ref().expect("staging");
        if !st.coherent {
            let range = [vk::MappedMemoryRange::default()
                .memory(st.buf.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: memory is mapped.
            unsafe { self.device.invalidate_mapped_memory_ranges(&range) }
                .map_err(|e| vk_err("invalidate staging memory", e))?;
        }
        // SAFETY: the copy finished (submit waits on the fence) and staging holds len bytes.
        unsafe { std::ptr::copy_nonoverlapping(st.ptr, out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    fn submit(&mut self, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        if self.poisoned {
            return Err(CoreError::Backend(
                "Vulkan backend: device is unusable after a fence timeout or device loss".into(),
            ));
        }
        let d = &self.device;
        let cb = self.command_buffer;
        // SAFETY: command buffer is not in flight (previous submits are waited on).
        unsafe {
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| vk_err("reset command buffer", e))?;
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| vk_err("begin command buffer", e))?;
            record(d, cb);
            d.end_command_buffer(cb)
                .map_err(|e| vk_err("end command buffer", e))?;
            d.reset_fences(&[self.fence])
                .map_err(|e| vk_err("reset fence", e))?;
            let cbs = [cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            d.queue_submit(self.queue, &submit, self.fence)
                .map_err(|e| vk_err("queue submit", e))?;
            if let Err(e) = d.wait_for_fences(&[self.fence], true, 60_000_000_000) {
                // The submission may still be running: wait for the device before any
                // later call could reset the command buffer or free buffers, and do not
                // reuse this context.
                self.poisoned = true;
                let _ = d.device_wait_idle();
                return Err(vk_err("wait for fence", e));
            }
        }
        Ok(())
    }

    /// Record a compute dispatch with a synchronization2 barrier before and after.
    fn dispatch(
        &mut self,
        kernel: Kernel,
        buffers: &[vk::Buffer],
        push: &[u8],
        groups: u32,
    ) -> Result<()> {
        if groups > self.max_groups[0] {
            return Err(CoreError::Shape(format!(
                "Vulkan backend: dispatch of {groups} workgroups exceeds the device limit {}",
                self.max_groups[0]
            )));
        }
        let p = self.pipelines.get(&kernel).expect("pipeline built at init");
        let (pipeline, layout, set_layout) = (p.pipeline, p.layout, p.set_layout);
        let d = &self.device;
        // SAFETY: descriptor pool is reset before reuse; sets are freed by the reset.
        let set = unsafe {
            d.reset_descriptor_pool(self.descriptor_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| vk_err("reset descriptor pool", e))?;
            let layouts = [set_layout];
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&layouts),
            )
            .map_err(|e| vk_err("allocate descriptor set", e))?[0]
        };
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
            .iter()
            .map(|&b| {
                [vk::DescriptorBufferInfo {
                    buffer: b,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                }]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        // SAFETY: writes reference live buffers.
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        self.submit(|d, cb| {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                )];
            let dep = vk::DependencyInfo::default().memory_barriers(&before);
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::HOST,
                )
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::HOST_READ)];
            let dep_after = vk::DependencyInfo::default().memory_barriers(&after);
            // SAFETY: pipeline, layout and set are valid and compatible.
            unsafe {
                d.cmd_pipeline_barrier2(cb, &dep);
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &[set],
                    &[],
                );
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                d.cmd_dispatch(cb, groups.max(1), 1, 1);
                d.cmd_pipeline_barrier2(cb, &dep_after);
            }
        })
    }

    fn destroy(&mut self) {
        // SAFETY: called once, after the device is idle; every handle was created by this context.
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(kv) = self.kv.take() {
                for b in kv.k.into_iter().chain(kv.v) {
                    self.device.destroy_buffer(b.buffer, None);
                    self.device.free_memory(b.memory, None);
                }
            }
            for (_, c) in self.weights.drain() {
                self.device.destroy_buffer(c.buf.buffer, None);
                self.device.free_memory(c.buf.memory, None);
            }
            for b in self.scratch.iter_mut().filter_map(|s| s.take()) {
                self.device.destroy_buffer(b.buffer, None);
                self.device.free_memory(b.memory, None);
            }
            for s in [self.staging_up.take(), self.staging_down.take()]
                .into_iter()
                .flatten()
            {
                self.device.unmap_memory(s.buf.memory);
                self.device.destroy_buffer(s.buf.buffer, None);
                self.device.free_memory(s.buf.memory, None);
            }
            for (_, p) in self.pipelines.drain() {
                self.device.destroy_pipeline(p.pipeline, None);
                self.device.destroy_pipeline_layout(p.layout, None);
                self.device
                    .destroy_descriptor_set_layout(p.set_layout, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                self.device
                    .destroy_descriptor_pool(self.descriptor_pool, None);
            }
            if self.fence != vk::Fence::null() {
                self.device.destroy_fence(self.fence, None);
            }
            if self.command_pool != vk::CommandPool::null() {
                self.device.destroy_command_pool(self.command_pool, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Whether the device supports the cooperative-matrix configuration used by the batched
/// F16 product shader: subgroup scope, M = N = K = 16, F16 inputs, F32 accumulator.
fn coop_config_supported(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> bool {
    let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut feats = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut coop)
        .push_next(&mut f16);
    // SAFETY: physical device belongs to this instance; the feature chain is valid.
    unsafe { instance.get_physical_device_features2(physical, &mut feats) };
    if coop.cooperative_matrix == 0 || f16.shader_float16 == 0 {
        return false;
    }
    let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    // SAFETY: the extension is advertised by this device.
    let props = unsafe { cm.get_physical_device_cooperative_matrix_properties(physical) };
    props.is_ok_and(|list| {
        list.iter().any(|p| {
            p.scope == vk::ScopeKHR::SUBGROUP
                && p.m_size == 16
                && p.n_size == 16
                && p.k_size == 16
                && p.a_type == vk::ComponentTypeKHR::FLOAT16
                && p.b_type == vk::ComponentTypeKHR::FLOAT16
                && p.c_type == vk::ComponentTypeKHR::FLOAT32
                && p.result_type == vk::ComponentTypeKHR::FLOAT32
        })
    })
}

/// Whether the device can pin the compute subgroup size (subgroup size control for the
/// compute stage, with the device subgroup size inside the supported range).
fn subgroup_size_control_supported(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let mut feats13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut feats13);
    // SAFETY: physical device belongs to this instance; the feature chain is valid.
    unsafe { instance.get_physical_device_features2(physical, &mut feats) };
    if feats13.subgroup_size_control == 0 {
        return false;
    }
    let mut props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props_sg = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
    // SAFETY: as above.
    unsafe {
        instance.get_physical_device_properties2(physical, &mut props2);
        instance.get_physical_device_properties2(physical, &mut props_sg);
    }
    props
        .required_subgroup_size_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        && subgroup.subgroup_size >= props.min_subgroup_size
        && subgroup.subgroup_size <= props.max_subgroup_size
}

pub(super) fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and any bit pattern is valid.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: as above; every bit pattern is a valid f32.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Experimental Vulkan compute backend.
pub struct VulkanBackend {
    ctx: Mutex<Ctx>,
    info: VulkanDeviceInfo,
}

impl std::fmt::Debug for VulkanBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanBackend")
            .field("device", &self.info)
            .finish()
    }
}

impl VulkanBackend {
    /// Open the Vulkan loader, pick a Vulkan 1.3 compute device (discrete GPUs first) and
    /// build the compute pipelines. Errors are clear and actionable.
    pub fn try_new() -> Result<Self> {
        let ctx = Ctx::new()?;
        let info = ctx.info.clone();
        Ok(Self {
            ctx: Mutex::new(ctx),
            info,
        })
    }

    pub fn device_info(&self) -> &VulkanDeviceInfo {
        &self.info
    }

    pub fn device_name(&self) -> &str {
        &self.info.name
    }

    fn lock(&self) -> Result<MutexGuard<'_, Ctx>> {
        let ctx = self
            .ctx
            .lock()
            .map_err(|_| CoreError::Backend("Vulkan backend: internal lock poisoned".into()))?;
        if ctx.poisoned {
            return Err(CoreError::Backend(
                "Vulkan backend: device is unusable after a fence timeout or device loss".into(),
            ));
        }
        Ok(ctx)
    }

    /// Number of cached weight buffers (for tests).
    pub fn cached_weights(&self) -> usize {
        self.ctx.lock().map(|c| c.weights.len()).unwrap_or(0)
    }

    fn run_matvec(
        &self,
        weight: &[u8],
        ty: TensorType,
        k: usize,
        n: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let Some(kernel) = matvec_kernel(ty) else {
            return CpuBackend.matmul_vec(weight, ty, k, n, x, out);
        };
        let block_ok = blocks_ok(ty, k);
        if n == 0 || k == 0 || !block_ok || x.len() < k || out.len() < n {
            // Let the CPU reference handle empty shapes and report shape errors.
            return CpuBackend.matmul_vec(weight, ty, k, n, x, out);
        }
        let mut ctx = self.lock()?;
        let w = ctx.weight(weight, ty)?;
        let xb = ctx.scratch_ensure(0, (k * 4) as u64)?;
        let ob = ctx.scratch_ensure(1, (n * 4) as u64)?;
        ctx.upload_to(xb, f32_bytes(&x[..k]))?;
        let mut push = Vec::with_capacity(8);
        push_u32(&mut push, u32_of(k)?);
        push_u32(&mut push, u32_of(n)?);
        if ty == TensorType::F16 || ty == TensorType::BF16 {
            push_u32(&mut push, f16_flag(ty));
        }
        let groups = u32_of(n)?.div_ceil(WORKGROUP_ROWS);
        ctx.dispatch(kernel, &[w, xb, ob], &push, groups)?;
        ctx.download_from(ob, f32_bytes_mut(&mut out[..n]))
    }

    /// F32 matrix-matrix product over rows input rows:
    /// out[r * n + j] = sum_i W[j * k + i] * x[r * k + i].
    /// x holds rows * k values and out receives rows * n.
    pub fn matmul_f32(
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
                "Vulkan matmul: x {} < rows*k {}, or out {} < rows*n {}",
                x.len(),
                rows * k,
                out.len(),
                rows * n
            )));
        }
        if weight.len() < k * n * 4 {
            return Err(CoreError::Shape("F32 matmul OOB".into()));
        }
        if rows == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            out[..rows * n].fill(0.0);
            return Ok(());
        }
        let mut ctx = self.lock()?;
        let w = ctx.weight(&weight[..k * n * 4], TensorType::F32)?;
        let xb = ctx.scratch_ensure(0, (rows * k * 4) as u64)?;
        let ob = ctx.scratch_ensure(1, (rows * n * 4) as u64)?;
        ctx.upload_to(xb, f32_bytes(&x[..rows * k]))?;
        let mut push = Vec::with_capacity(12);
        push_u32(&mut push, u32_of(k)?);
        push_u32(&mut push, u32_of(n)?);
        push_u32(&mut push, u32_of(rows)?);
        let groups = u32_of(checked_mul(rows, n)?)?.div_ceil(WORKGROUP_ROWS);
        ctx.dispatch(Kernel::MatmulF32, &[w, xb, ob], &push, groups)?;
        ctx.download_from(ob, f32_bytes_mut(&mut out[..rows * n]))
    }

    /// Upload inputs into scratch buffers, dispatch, and download scratch buffer result.
    fn run_elementwise(
        &self,
        kernel: Kernel,
        inputs: &[&[f32]],
        result: usize,
        out_len: usize,
        push: &[u8],
        groups: u32,
    ) -> Result<Vec<f32>> {
        let mut ctx = self.lock()?;
        let mut bufs = Vec::with_capacity(inputs.len());
        for (i, inp) in inputs.iter().enumerate() {
            let b = ctx.scratch_ensure(i, (inp.len() * 4) as u64)?;
            ctx.upload_to(b, f32_bytes(inp))?;
            bufs.push(b);
        }
        ctx.dispatch(kernel, &bufs, push, groups)?;
        let mut out = vec![0.0f32; out_len];
        let src = bufs[result];
        ctx.download_from(src, f32_bytes_mut(&mut out))?;
        Ok(out)
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        if let Ok(ctx) = self.ctx.get_mut() {
            ctx.destroy();
        }
    }
}

impl Backend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn name(&self) -> &'static str {
        "vulkan"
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
        self.run_matvec(weight, ty, k, n, x, out)
    }

    fn matmul_f32(
        &self,
        weight: &[u8],
        k: usize,
        n: usize,
        rows: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        VulkanBackend::matmul_f32(self, weight, k, n, rows, x, out)
    }

    fn rmsnorm(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
        gemma: bool,
    ) -> Result<()> {
        if x.is_empty() || weight.len() != x.len() || out.len() < x.len() {
            if gemma {
                crate::ops::rmsnorm_gemma(x, weight, eps, out);
            } else {
                crate::ops::rmsnorm(x, weight, eps, out);
            }
            return Ok(());
        }
        let mut push = Vec::with_capacity(16);
        push_u32(&mut push, u32_of(x.len())?);
        push_u32(&mut push, 1);
        push_u32(&mut push, u32::from(gemma));
        push.extend_from_slice(&eps.to_le_bytes());
        let placeholder = vec![0.0f32; x.len()];
        let res = self.run_elementwise(
            Kernel::RmsNorm,
            &[x, weight, &placeholder],
            2,
            x.len(),
            &push,
            1,
        )?;
        out[..x.len()].copy_from_slice(&res);
        Ok(())
    }

    fn silu_inplace(&self, x: &mut [f32]) -> Result<()> {
        if x.is_empty() {
            return Ok(());
        }
        let mut push = Vec::with_capacity(4);
        push_u32(&mut push, u32_of(x.len())?);
        let groups = u32_of(x.len())?.div_ceil(WORKGROUP_ELEMS);
        let input: Vec<f32> = x.to_vec();
        let res = self.run_elementwise(Kernel::Silu, &[&input], 0, x.len(), &push, groups)?;
        x.copy_from_slice(&res);
        Ok(())
    }

    fn silu_mul_inplace(&self, gate: &mut [f32], up: &[f32]) -> Result<()> {
        if gate.is_empty() {
            return Ok(());
        }
        if up.len() < gate.len() {
            return Err(CoreError::Shape("silu_mul: up shorter than gate".into()));
        }
        let mut push = Vec::with_capacity(4);
        push_u32(&mut push, u32_of(gate.len())?);
        let groups = u32_of(gate.len())?.div_ceil(WORKGROUP_ELEMS);
        let g: Vec<f32> = gate.to_vec();
        let res = self.run_elementwise(
            Kernel::SiluMul,
            &[&g, &up[..gate.len()]],
            0,
            gate.len(),
            &push,
            groups,
        )?;
        gate.copy_from_slice(&res);
        Ok(())
    }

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
        let n_rot_c = n_rot.min(head_dim);
        if n_rot_c < 2 || n_heads == 0 || q_or_k.len() != n_heads * head_dim {
            Backend::rope(
                &CpuBackend,
                q_or_k,
                n_heads,
                head_dim,
                pos,
                freq_base,
                n_rot,
                freq_factors,
                neox,
            )
            .expect("CPU RoPE does not fail");
            return Ok(());
        }
        let half = n_rot_c / 2;
        let factors: Vec<f32> = match freq_factors {
            Some(ff) if !neox && ff.len() >= half => ff[..half].to_vec(),
            Some(_) if !neox => {
                Backend::rope(
                    &CpuBackend,
                    q_or_k,
                    n_heads,
                    head_dim,
                    pos,
                    freq_base,
                    n_rot,
                    freq_factors,
                    neox,
                )
                .expect("CPU RoPE does not fail");
                return Ok(());
            }
            _ => vec![1.0f32; half],
        };
        let use_ff = freq_factors.is_some() && !neox;
        let mut push = Vec::with_capacity(28);
        for v in [
            u32_of(n_heads)?,
            u32_of(head_dim)?,
            u32_of(n_rot_c)?,
            u32_of(pos)?,
            u32::from(neox),
            u32::from(use_ff),
        ] {
            push_u32(&mut push, v);
        }
        push.extend_from_slice(&freq_base.to_le_bytes());
        let data: Vec<f32> = q_or_k.to_vec();
        let groups = u32_of(checked_mul(n_heads, half)?)?.div_ceil(WORKGROUP_ROWS);
        let res = self.run_elementwise(
            Kernel::Rope,
            &[&data, &factors],
            0,
            data.len(),
            &push,
            groups,
        )?;
        q_or_k.copy_from_slice(&res);
        Ok(())
    }

    fn as_vulkan(&self) -> Option<&VulkanBackend> {
        Some(self)
    }
}

/// One compute dispatch inside a recorded sequence.
pub(super) struct Step {
    pub(super) kernel: Kernel,
    pub(super) buffers: Vec<vk::Buffer>,
    pub(super) push: Vec<u8>,
    pub(super) groups: [u32; 3],
}

/// A host-to-device copy recorded at the start of a sequence.
pub(super) struct Upload {
    pub(super) dst: vk::Buffer,
    /// Byte offset in `dst`.
    pub(super) dst_offset: u64,
    pub(super) bytes: Vec<u8>,
}

/// A device-to-host copy recorded at the end of a sequence.
pub(super) struct Download {
    pub(super) src: vk::Buffer,
    /// Byte offset in `src`.
    pub(super) src_offset: u64,
    pub(super) len: usize,
}

impl Ctx {
    /// Check a recorded sequence before it is submitted (see verify.rs).
    fn check_sequence(
        &self,
        uploads: &[Upload],
        steps: &[Step],
        downloads: &[Download],
    ) -> Result<()> {
        verify::check_sequence(
            uploads,
            steps,
            downloads,
            &|b| self.live_buffer_size(b),
            self.max_groups,
        )
    }

    /// Look up the allocated byte size of a currently live device buffer owned by this context.
    pub(super) fn live_buffer_size(&self, handle: vk::Buffer) -> Option<u64> {
        if let Some(b) = self.scratch.iter().flatten().find(|b| b.buffer == handle) {
            return Some(b.size);
        }
        if let Some(c) = self.weights.values().find(|c| c.buf.buffer == handle) {
            return Some(c.buf.size);
        }
        if let Some(kv) = &self.kv {
            if let Some(b) = kv.k.iter().chain(&kv.v).find(|b| b.buffer == handle) {
                return Some(b.size);
            }
        }
        if let Some(st) = &self.staging_up {
            if st.buf.buffer == handle {
                return Some(st.buf.size);
            }
        }
        if let Some(st) = &self.staging_down {
            if st.buf.buffer == handle {
                return Some(st.buf.size);
            }
        }
        None
    }

    /// Record `uploads`, then every step with compute-to-compute barriers between them, then
    /// `downloads`, and run it as one submission per direction: activations stay in device
    /// buffers between steps and only the requested results come back to the host.
    pub(super) fn run_sequence(
        &mut self,
        uploads: &[Upload],
        steps: &[Step],
        downloads: &[Download],
    ) -> Result<Vec<Vec<u8>>> {
        self.check_sequence(uploads, steps, downloads)?;
        // Stage all uploads into one host-visible buffer.
        let mut up_total = 0usize;
        for u in uploads {
            up_total = up_total
                .checked_add(u.bytes.len().next_multiple_of(4))
                .ok_or_else(|| CoreError::Shape("Vulkan upload size overflow".into()))?;
        }
        if up_total > 0 {
            self.staging(true, up_total as u64)?;
            let st = self.staging_up.as_ref().expect("staging");
            let mut off = 0usize;
            for u in uploads {
                // SAFETY: staging is mapped and large enough for all uploads.
                unsafe {
                    std::ptr::copy_nonoverlapping(u.bytes.as_ptr(), st.ptr.add(off), u.bytes.len())
                };
                off += u.bytes.len().next_multiple_of(4);
            }
            if !st.coherent {
                let range = [vk::MappedMemoryRange::default()
                    .memory(st.buf.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                // SAFETY: memory is mapped.
                unsafe { self.device.flush_mapped_memory_ranges(&range) }
                    .map_err(|e| vk_err("flush staging memory", e))?;
            }
        }
        let mut down_total = 0usize;
        for d in downloads {
            down_total = down_total
                .checked_add(d.len.next_multiple_of(4))
                .ok_or_else(|| CoreError::Shape("Vulkan download size overflow".into()))?;
        }
        if down_total > 0 {
            self.staging(false, down_total as u64)?;
        }

        // One descriptor set per step, allocated before recording.
        let mut sets = Vec::with_capacity(steps.len());
        if !steps.is_empty() {
            let d = &self.device;
            // SAFETY: previous submissions have completed (each submit waits on the fence).
            unsafe {
                d.reset_descriptor_pool(
                    self.descriptor_pool,
                    vk::DescriptorPoolResetFlags::empty(),
                )
                .map_err(|e| vk_err("reset descriptor pool", e))?;
            }
            for s in steps {
                let p = self.pipelines.get(&s.kernel).ok_or_else(|| {
                    CoreError::Backend("Vulkan backend: kernel unavailable".into())
                })?;
                let layouts = [p.set_layout];
                // SAFETY: pool has room for the sequence (checked by the caller) .
                let set = unsafe {
                    d.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(self.descriptor_pool)
                            .set_layouts(&layouts),
                    )
                }
                .map_err(|e| vk_err("allocate descriptor set", e))?[0];
                let infos: Vec<[vk::DescriptorBufferInfo; 1]> = s
                    .buffers
                    .iter()
                    .map(|&b| {
                        [vk::DescriptorBufferInfo::default()
                            .buffer(b)
                            .offset(0)
                            .range(vk::WHOLE_SIZE)]
                    })
                    .collect();
                let writes: Vec<vk::WriteDescriptorSet> = infos
                    .iter()
                    .enumerate()
                    .map(|(i, info)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(i as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(info)
                    })
                    .collect();
                // SAFETY: writes reference live buffers.
                unsafe { d.update_descriptor_sets(&writes, &[]) };
                sets.push(set);
            }
        }

        let up_src = self.staging_up.as_ref().map(|s| s.buf.buffer);
        let down_dst = self.staging_down.as_ref().map(|s| s.buf.buffer);
        let pipes: Vec<(Kernel, vk::Pipeline, vk::PipelineLayout)> = steps
            .iter()
            .map(|s| {
                let p = &self.pipelines[&s.kernel];
                (s.kernel, p.pipeline, p.layout)
            })
            .collect();
        self.submit(|d, cb| {
            // SAFETY: buffers and pipelines are valid for the recorded commands.
            unsafe {
                let mut off = 0u64;
                for u in uploads {
                    if !u.bytes.is_empty() {
                        let region = [vk::BufferCopy::default()
                            .src_offset(off)
                            .dst_offset(u.dst_offset)
                            .size(u.bytes.len() as u64)];
                        d.cmd_copy_buffer(cb, up_src.expect("staging"), u.dst, &region);
                    }
                    off += u.bytes.len().next_multiple_of(4) as u64;
                }
                let before = [vk::MemoryBarrier2::default()
                    .src_stage_mask(
                        vk::PipelineStageFlags2::ALL_TRANSFER
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    )
                    .src_access_mask(
                        vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    )
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_STORAGE_READ
                            | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    )];
                for (i, (s, set)) in steps.iter().zip(&sets).enumerate() {
                    let (_, pipeline, layout) = pipes[i];
                    let dep = vk::DependencyInfo::default().memory_barriers(&before);
                    d.cmd_pipeline_barrier2(cb, &dep);
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        layout,
                        0,
                        &[*set],
                        &[],
                    );
                    d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &s.push);
                    d.cmd_dispatch(
                        cb,
                        s.groups[0].max(1),
                        s.groups[1].max(1),
                        s.groups[2].max(1),
                    );
                }
                let after = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                let dep_after = vk::DependencyInfo::default().memory_barriers(&after);
                d.cmd_pipeline_barrier2(cb, &dep_after);
                let mut off = 0u64;
                for dl in downloads {
                    if dl.len > 0 {
                        let region = [vk::BufferCopy::default()
                            .src_offset(dl.src_offset)
                            .dst_offset(off)
                            .size(dl.len as u64)];
                        d.cmd_copy_buffer(cb, dl.src, down_dst.expect("staging"), &region);
                    }
                    off += dl.len.next_multiple_of(4) as u64;
                }
            }
        })?;
        self.graph_submits += 1;

        let mut out = Vec::with_capacity(downloads.len());
        if down_total > 0 {
            let st = self.staging_down.as_ref().expect("staging");
            if !st.coherent {
                let range = [vk::MappedMemoryRange::default()
                    .memory(st.buf.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                // SAFETY: memory is mapped.
                unsafe { self.device.invalidate_mapped_memory_ranges(&range) }
                    .map_err(|e| vk_err("invalidate staging memory", e))?;
            }
            let mut off = 0usize;
            for dl in downloads {
                let mut v = vec![0u8; dl.len];
                // SAFETY: the copy finished and staging holds the downloaded bytes.
                unsafe { std::ptr::copy_nonoverlapping(st.ptr.add(off), v.as_mut_ptr(), dl.len) };
                out.push(v);
                off += dl.len.next_multiple_of(4);
            }
        } else {
            out.resize(downloads.len(), Vec::new());
        }
        Ok(out)
    }
}

/// Bytes per block and weights per block of a tensor type the Vulkan kernels support.
pub(super) fn block_layout(ty: TensorType) -> Option<(usize, usize)> {
    Some(match ty {
        TensorType::F32 => (4, 1),
        TensorType::F16 | TensorType::BF16 => (2, 1),
        TensorType::Q4_0 => (18, 32),
        TensorType::Q4_1 => (20, 32),
        TensorType::Q5_0 => (22, 32),
        TensorType::Q5_1 => (24, 32),
        TensorType::Q8_0 => (34, 32),
        TensorType::Q2_K => (84, 256),
        TensorType::Q3_K => (110, 256),
        TensorType::Q4_K => (144, 256),
        TensorType::Q5_K => (176, 256),
        TensorType::Q6_K => (210, 256),
        _ => return None,
    })
}

pub(super) fn matvec_kernel(ty: TensorType) -> Option<Kernel> {
    Some(match ty {
        TensorType::F32 => Kernel::MatvecF32,
        TensorType::F16 | TensorType::BF16 => Kernel::MatvecF16,
        TensorType::Q8_0 => Kernel::MatvecQ8_0,
        TensorType::Q4_K => Kernel::MatvecQ4K,
        TensorType::Q6_K => Kernel::MatvecQ6K,
        TensorType::Q4_0 => Kernel::MatvecQ4_0,
        TensorType::Q4_1 => Kernel::MatvecQ4_1,
        TensorType::Q5_0 => Kernel::MatvecQ5_0,
        TensorType::Q5_1 => Kernel::MatvecQ5_1,
        TensorType::Q2_K => Kernel::MatvecQ2K,
        TensorType::Q3_K => Kernel::MatvecQ3K,
        TensorType::Q5_K => Kernel::MatvecQ5K,
        _ => return None,
    })
}

pub(super) fn matmul_kernel(ty: TensorType) -> Option<Kernel> {
    Some(match ty {
        TensorType::F32 => Kernel::MatmulF32,
        TensorType::F16 | TensorType::BF16 => Kernel::MatmulF16,
        TensorType::Q8_0 => Kernel::MatmulQ8_0,
        TensorType::Q4_K => Kernel::MatmulQ4K,
        TensorType::Q6_K => Kernel::MatmulQ6K,
        TensorType::Q4_0 => Kernel::MatmulQ4_0,
        TensorType::Q4_1 => Kernel::MatmulQ4_1,
        TensorType::Q5_0 => Kernel::MatmulQ5_0,
        TensorType::Q5_1 => Kernel::MatmulQ5_1,
        TensorType::Q2_K => Kernel::MatmulQ2K,
        TensorType::Q3_K => Kernel::MatmulQ3K,
        TensorType::Q5_K => Kernel::MatmulQ5K,
        _ => return None,
    })
}

/// Whether `k` is a whole number of blocks for `ty`.
pub(super) fn blocks_ok(ty: TensorType, k: usize) -> bool {
    match block_layout(ty) {
        Some((_, per)) => k.is_multiple_of(per),
        None => false,
    }
}

pub(super) fn weight_bytes_needed(ty: TensorType, k: usize, n: usize) -> Option<usize> {
    let (bytes, per) = block_layout(ty)?;
    n.checked_mul(k / per)?.checked_mul(bytes)
}

/// Convert a size or index to a push-constant value without truncation.
pub(super) fn u32_of(v: usize) -> Result<u32> {
    u32::try_from(v)
        .map_err(|_| CoreError::Shape(format!("Vulkan backend: value {v} does not fit in 32 bits")))
}

/// Checked product of sizes.
pub(super) fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| CoreError::Shape("Vulkan backend: size computation overflow".into()))
}

pub(super) fn push_of(vals: &[u32]) -> Vec<u8> {
    let mut v = Vec::with_capacity(vals.len() * 4);
    for x in vals {
        push_u32(&mut v, *x);
    }
    v
}

/// Whether an environment switch leaves a feature enabled. The switches default to on:
/// an unset or empty value, or any value other than 0, false, off or no
/// (case-insensitive, surrounding whitespace ignored), keeps the feature enabled.
pub(crate) fn env_switch_enabled(value: Option<&str>) -> bool {
    let Some(v) = value else {
        return true;
    };
    let v = v.trim();
    if v.is_empty() {
        return true;
    }
    !matches!(
        v.to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Conversion step from a weight matrix to the padded F16 layout of the cooperative-matrix
/// product. None when that type has no cooperative-matrix path.
pub(super) fn coop_weight_conversion(
    ty: TensorType,
    w: vk::Buffer,
    wh: vk::Buffer,
    k: usize,
    n: usize,
) -> Result<Option<Step>> {
    let (kernel, push) = match quant_kind(ty) {
        Some(kind) => (
            Kernel::QuantToF16,
            vec![
                k,
                n,
                k.next_multiple_of(16),
                n.next_multiple_of(16),
                kind as usize,
            ],
        ),
        None if ty == TensorType::F32 => (
            Kernel::F32ToF16,
            vec![k, n, k.next_multiple_of(16), n.next_multiple_of(16)],
        ),
        None => return Ok(None),
    };
    let elems = checked_mul(k.next_multiple_of(16), n.next_multiple_of(16))?;
    let per = if kernel == Kernel::QuantToF16 {
        u32_of(elems / 2)?.div_ceil(WORKGROUP_ELEMS)
    } else {
        u32_of(elems)?.div_ceil(WORKGROUP_ELEMS)
    };
    let mut push_u = Vec::with_capacity(push.len());
    for v in push {
        push_u.push(u32_of(v)?);
    }
    Ok(Some(Step {
        kernel,
        buffers: vec![w, wh],
        push: push_of(&push_u),
        groups: [per, 1, 1],
    }))
}

/// Type code of the quantized-to-F16 conversion shader.
pub(super) fn quant_kind(ty: TensorType) -> Option<u32> {
    Some(match ty {
        TensorType::Q4_0 => 0,
        TensorType::Q4_1 => 1,
        TensorType::Q5_0 => 2,
        TensorType::Q5_1 => 3,
        TensorType::Q8_0 => 4,
        TensorType::Q2_K => 5,
        TensorType::Q3_K => 6,
        TensorType::Q4_K => 7,
        TensorType::Q5_K => 8,
        TensorType::Q6_K => 9,
        _ => return None,
    })
}

pub(super) fn f16_flag(ty: TensorType) -> u32 {
    u32::from(ty == TensorType::BF16)
}

/// Weights of one gated feed-forward block, as raw tensor bytes.
#[derive(Clone, Copy, Debug)]
pub struct FfnWeights<'a> {
    /// RMSNorm weight, `n_embd` F32 values.
    pub norm: &'a [f32],
    pub gate: (&'a [u8], TensorType),
    pub up: (&'a [u8], TensorType),
    pub down: (&'a [u8], TensorType),
    pub n_embd: usize,
    pub n_ff: usize,
    pub eps: f32,
}

/// Which kernel computed a batched product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatmulPath {
    /// One invocation per output value.
    Scalar,
    /// VK_KHR_cooperative_matrix, 16x16x16 F16 inputs with F32 accumulation.
    CooperativeMatrix,
}

impl VulkanBackend {
    /// Whether the cooperative-matrix kernels are available on this device.
    pub fn cooperative_matrix_enabled(&self) -> bool {
        self.ctx
            .lock()
            .map(|c| c.cooperative_matrix)
            .unwrap_or(false)
    }

    /// Number of device-resident sequence submissions so far (for tests).
    pub fn graph_submissions(&self) -> u64 {
        self.ctx.lock().map(|c| c.graph_submits).unwrap_or(0)
    }

    /// Number of cooperative-matrix products recorded by resident layers so far (for tests).
    pub fn resident_cooperative_products(&self) -> u64 {
        self.ctx
            .lock()
            .map(|c| c.resident_coop_products)
            .unwrap_or(0)
    }

    /// Dequantize a quantized weight matrix on the device into the padded F16 layout used by
    /// cooperative-matrix products, and return it as F32: n padded to a multiple of 16 rows
    /// by k padded to a multiple of 16 columns. This conversion does not need cooperative
    /// matrices, so it also runs on devices that use the scalar fallback.
    pub fn dequantize_to_f16(
        &self,
        weight: &[u8],
        ty: TensorType,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        let Some(need) = weight_bytes_needed(ty, k, n).filter(|_| quant_kind(ty).is_some()) else {
            return Err(CoreError::Backend(format!(
                "Vulkan backend: quantized conversion does not support {ty:?}"
            )));
        };
        if k == 0 || n == 0 || !blocks_ok(ty, k) || weight.len() < need {
            return Err(CoreError::Shape(
                "Vulkan quantized conversion: shape mismatch".into(),
            ));
        }
        let mut ctx = self.lock()?;
        let w = ctx.weight(&weight[..need], ty)?;
        let elems = checked_mul(k.next_multiple_of(16), n.next_multiple_of(16))?;
        let wh = ctx.scratch_ensure(3, checked_mul(elems, 2)? as u64)?;
        let step = coop_weight_conversion(ty, w, wh, k, n)?.expect("quantized type");
        let res = ctx.run_sequence(
            &[],
            &[step],
            &[Download {
                src: wh,
                src_offset: 0,
                len: elems * 2,
            }],
        )?;
        Ok(res[0]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| crate::quant::f16_to_f32(u16::from_le_bytes(*b)))
            .collect())
    }

    /// Whether the Vulkan kernels support matrix products on TYB.
    pub fn supports_type(ty: TensorType) -> bool {
        block_layout(ty).is_some()
    }

    /// Matrix-matrix product over `rows` input rows for any supported weight type:
    /// `out[r * n + j] = sum_i W[j * k + i] * x[r * k + i]`.
    ///
    /// F32 and supported quantized weights use the cooperative-matrix kernel when the device
    /// supports it and use_cooperative is true (quantized weights are dequantized to F16 on
    /// the device first); otherwise, and for every other type, one invocation computes each
    /// output value. Returns the path used.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_rows(
        &self,
        weight: &[u8],
        ty: TensorType,
        k: usize,
        n: usize,
        rows: usize,
        x: &[f32],
        out: &mut [f32],
        use_cooperative: bool,
    ) -> Result<MatmulPath> {
        let Some(kernel) = matmul_kernel(ty) else {
            return Err(CoreError::Backend(format!(
                "Vulkan backend: batched product does not support {ty:?}"
            )));
        };
        if x.len() < rows * k || out.len() < rows * n {
            return Err(CoreError::Shape(format!(
                "Vulkan matmul: x {} < rows*k {}, or out {} < rows*n {}",
                x.len(),
                rows * k,
                out.len(),
                rows * n
            )));
        }
        if !blocks_ok(ty, k) {
            return Err(CoreError::Shape(format!(
                "Vulkan matmul: k {k} is not a whole number of {ty:?} blocks"
            )));
        }
        let need = weight_bytes_needed(ty, k, n).unwrap_or(usize::MAX);
        if weight.len() < need {
            return Err(CoreError::Shape(format!(
                "Vulkan matmul: weight bytes {} < {need}",
                weight.len()
            )));
        }
        if rows == 0 || n == 0 {
            return Ok(MatmulPath::Scalar);
        }
        if k == 0 {
            out[..rows * n].fill(0.0);
            return Ok(MatmulPath::Scalar);
        }
        let mut ctx = self.lock()?;
        let w = ctx.weight(&weight[..need], ty)?;
        if (ty == TensorType::F32 || quant_kind(ty).is_some())
            && use_cooperative
            && ctx.cooperative_matrix
        {
            Self::coop_matmul(
                &mut ctx,
                w,
                ty,
                k,
                n,
                rows,
                &x[..rows * k],
                &mut out[..rows * n],
            )?;
            return Ok(MatmulPath::CooperativeMatrix);
        }
        let xb = ctx.scratch_ensure(0, (rows * k * 4) as u64)?;
        let ob = ctx.scratch_ensure(1, (rows * n * 4) as u64)?;
        let mut push = vec![u32_of(k)?, u32_of(n)?, u32_of(rows)?];
        if ty == TensorType::F16 || ty == TensorType::BF16 {
            push.push(f16_flag(ty));
        }
        let groups = u32_of(checked_mul(rows, n)?)?.div_ceil(WORKGROUP_ROWS);
        let res = ctx.run_sequence(
            &[Upload {
                dst: xb,
                dst_offset: 0,
                bytes: f32_bytes(&x[..rows * k]).to_vec(),
            }],
            &[Step {
                kernel,
                buffers: vec![w, xb, ob],
                push: push_of(&push),
                groups: [groups, 1, 1],
            }],
            &[Download {
                src: ob,
                src_offset: 0,
                len: rows * n * 4,
            }],
        )?;
        f32_bytes_mut(&mut out[..rows * n]).copy_from_slice(&res[0]);
        Ok(MatmulPath::Scalar)
    }

    /// F32 or quantized batched product through cooperative matrices: convert W and x to F16 (padding to
    /// multiples of 16), run the cooperative-matrix kernel, and copy the rows x n result out
    /// of the padded output.
    #[allow(clippy::too_many_arguments)]
    fn coop_matmul(
        ctx: &mut Ctx,
        w: vk::Buffer,
        ty: TensorType,
        k: usize,
        n: usize,
        rows: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let kpad = k.next_multiple_of(16);
        let npad = n.next_multiple_of(16);
        let rpad = rows.next_multiple_of(16);
        let wh = ctx.scratch_ensure(3, checked_mul(checked_mul(npad, kpad)?, 2)? as u64)?;
        let xh = ctx.scratch_ensure(4, checked_mul(checked_mul(rpad, kpad)?, 2)? as u64)?;
        let xb = ctx.scratch_ensure(0, checked_mul(checked_mul(rows, k)?, 4)? as u64)?;
        let ob = ctx.scratch_ensure(5, checked_mul(checked_mul(rpad, npad)?, 4)? as u64)?;
        let steps = [
            coop_weight_conversion(ty, w, wh, k, n)?.expect("cooperative-matrix type"),
            Step {
                kernel: Kernel::F32ToF16,
                buffers: vec![xb, xh],
                push: push_of(&[u32_of(k)?, u32_of(rows)?, u32_of(kpad)?, u32_of(rpad)?]),
                groups: [
                    u32_of(checked_mul(rpad, kpad)?)?.div_ceil(WORKGROUP_ELEMS),
                    1,
                    1,
                ],
            },
            Step {
                kernel: Kernel::MatmulCoopF16,
                buffers: vec![wh, xh, ob],
                push: push_of(&[u32_of(kpad)?, u32_of(npad)?, u32_of(rpad)?]),
                groups: [u32_of(npad / 16)?, u32_of(rpad / 16)?, 1],
            },
        ];
        let res = ctx.run_sequence(
            &[Upload {
                dst: xb,
                dst_offset: 0,
                bytes: f32_bytes(x).to_vec(),
            }],
            &steps,
            &[Download {
                src: ob,
                src_offset: 0,
                len: rpad * npad * 4,
            }],
        )?;
        let padded = to_f32(&res[0]);
        for r in 0..rows {
            out[r * n..(r + 1) * n].copy_from_slice(&padded[r * npad..r * npad + n]);
        }
        Ok(())
    }

    /// Run a gated SiLU feed-forward block on the device as one submission:
    /// `x += down * (silu(gate * norm(x)) * (up * norm(x)))`, with plain RMSNorm.
    ///
    /// The normalized vector and the hidden activations stay in device buffers between the
    /// steps. Returns `Ok(false)` without changing `x` when a weight type has no Vulkan
    /// kernel, so the caller can use the per-operation path.
    pub fn ffn_silu_resident(&self, w: &FfnWeights<'_>, x: &mut [f32]) -> Result<bool> {
        let (d, ff) = (w.n_embd, w.n_ff);
        if x.len() < d || w.norm.len() < d || d == 0 || ff == 0 {
            return Err(CoreError::Shape(
                "Vulkan feed-forward block: shape mismatch".into(),
            ));
        }
        let mats = [(w.gate, d, ff), (w.up, d, ff), (w.down, ff, d)];
        for ((bytes, ty), k, n) in mats {
            if matvec_kernel(ty).is_none() || !blocks_ok(ty, k) {
                return Ok(false);
            }
            if bytes.len() < weight_bytes_needed(ty, k, n).unwrap_or(usize::MAX) {
                return Err(CoreError::Shape(
                    "Vulkan feed-forward block: short weight".into(),
                ));
            }
        }
        let mut ctx = self.lock()?;
        let mut wb = [vk::Buffer::null(); 3];
        for (i, ((bytes, ty), k, n)) in mats.into_iter().enumerate() {
            let need = weight_bytes_needed(ty, k, n).expect("supported type");
            wb[i] = ctx.weight(&bytes[..need], ty)?;
        }
        let bx = ctx.scratch_ensure(6, (d * 4) as u64)?;
        let bn = ctx.scratch_ensure(7, (d * 4) as u64)?;
        let bnorm = ctx.scratch_ensure(8, (d * 4) as u64)?;
        let bg = ctx.scratch_ensure(9, (ff * 4) as u64)?;
        let bu = ctx.scratch_ensure(2, (ff * 4) as u64)?;
        let bd = ctx.scratch_ensure(1, (d * 4) as u64)?;

        let mv = |kernel_ty: TensorType, k: usize, n: usize| -> Result<(Kernel, Vec<u8>, u32)> {
            let mut vals = vec![u32_of(k)?, u32_of(n)?];
            if kernel_ty == TensorType::F16 || kernel_ty == TensorType::BF16 {
                vals.push(f16_flag(kernel_ty));
            }
            Ok((
                matvec_kernel(kernel_ty).expect("supported type"),
                push_of(&vals),
                u32_of(n)?.div_ceil(WORKGROUP_ROWS),
            ))
        };
        let (kg, pg, gg) = mv(w.gate.1, d, ff)?;
        let (ku, pu, gu) = mv(w.up.1, d, ff)?;
        let (kd, pd, gd) = mv(w.down.1, ff, d)?;
        let mut norm_push = push_of(&[u32_of(d)?, 1, 0]);
        norm_push.extend_from_slice(&w.eps.to_le_bytes());
        let steps = [
            Step {
                kernel: Kernel::RmsNorm,
                buffers: vec![bx, bnorm, bn],
                push: norm_push,
                groups: [1, 1, 1],
            },
            Step {
                kernel: kg,
                buffers: vec![wb[0], bn, bg],
                push: pg,
                groups: [gg, 1, 1],
            },
            Step {
                kernel: ku,
                buffers: vec![wb[1], bn, bu],
                push: pu,
                groups: [gu, 1, 1],
            },
            Step {
                kernel: Kernel::SiluMul,
                buffers: vec![bg, bu],
                push: push_of(&[u32_of(ff)?]),
                groups: [u32_of(ff)?.div_ceil(WORKGROUP_ELEMS), 1, 1],
            },
            Step {
                kernel: kd,
                buffers: vec![wb[2], bg, bd],
                push: pd,
                groups: [gd, 1, 1],
            },
            Step {
                kernel: Kernel::Add,
                buffers: vec![bx, bd],
                push: push_of(&[u32_of(d)?]),
                groups: [u32_of(d)?.div_ceil(WORKGROUP_ELEMS), 1, 1],
            },
        ];
        let res = ctx.run_sequence(
            &[
                Upload {
                    dst: bx,
                    dst_offset: 0,
                    bytes: f32_bytes(&x[..d]).to_vec(),
                },
                Upload {
                    dst: bnorm,
                    dst_offset: 0,
                    bytes: f32_bytes(&w.norm[..d]).to_vec(),
                },
            ],
            &steps,
            &[Download {
                src: bx,
                src_offset: 0,
                len: d * 4,
            }],
        )?;
        f32_bytes_mut(&mut x[..d]).copy_from_slice(&res[0]);
        Ok(true)
    }
}

pub(super) fn to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}
