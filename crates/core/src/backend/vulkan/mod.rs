//! Experimental Vulkan compute backend (Phase 1): native Vulkan 1.3 compute through ash.
//!
//! The Vulkan loader (libvulkan.so.1, vulkan-1.dll, or libvulkan.dylib) is opened at run time
//! with ash::Entry::load(), so a build with the vulkan feature still starts on a machine
//! without Vulkan; it just reports that the backend is unavailable.
//!
//! Phase 1 runs one operation per submission: inputs are copied through a host-visible staging
//! buffer into device-local storage buffers, the compute shader runs, and the result is copied
//! back through staging. Weights are uploaded once and kept in device-local memory. Tensor
//! types outside Phase 1 (anything other than F32, Q8_0, Q4_K and Q6_K) and MoE expert
//! matmuls run on the CPU reference path.

use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::sync::{Mutex, MutexGuard};

use ash::vk;
use gguf::TensorType;

use super::{Backend, BackendKind, CpuBackend};
use crate::error::{CoreError, Result};

const WORKGROUP_ROWS: u32 = 64;
const WORKGROUP_ELEMS: u32 = 256;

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
enum Kernel {
    MatvecF32,
    MatmulF32,
    MatvecQ8_0,
    MatvecQ4K,
    MatvecQ6K,
    RmsNorm,
    Silu,
    SiluMul,
    Rope,
}

impl Kernel {
    const ALL: [Kernel; 9] = [
        Kernel::MatvecF32,
        Kernel::MatmulF32,
        Kernel::MatvecQ8_0,
        Kernel::MatvecQ4K,
        Kernel::MatvecQ6K,
        Kernel::RmsNorm,
        Kernel::Silu,
        Kernel::SiluMul,
        Kernel::Rope,
    ];

    fn spirv(self) -> &'static [u8] {
        match self {
            Kernel::MatvecF32 => include_bytes!("shaders/matvec_f32.spv"),
            Kernel::MatmulF32 => include_bytes!("shaders/matmul_f32.spv"),
            Kernel::MatvecQ8_0 => include_bytes!("shaders/matvec_q8_0.spv"),
            Kernel::MatvecQ4K => include_bytes!("shaders/matvec_q4_k.spv"),
            Kernel::MatvecQ6K => include_bytes!("shaders/matvec_q6_k.spv"),
            Kernel::RmsNorm => include_bytes!("shaders/rmsnorm.spv"),
            Kernel::Silu => include_bytes!("shaders/silu.spv"),
            Kernel::SiluMul => include_bytes!("shaders/silu_mul.spv"),
            Kernel::Rope => include_bytes!("shaders/rope.spv"),
        }
    }

    fn bindings(self) -> u32 {
        match self {
            Kernel::Silu => 1,
            Kernel::SiluMul | Kernel::Rope => 2,
            _ => 3,
        }
    }

    fn push_bytes(self) -> u32 {
        match self {
            Kernel::MatvecF32 | Kernel::MatvecQ8_0 | Kernel::MatvecQ4K | Kernel::MatvecQ6K => 8,
            Kernel::MatmulF32 => 12,
            Kernel::RmsNorm => 16,
            Kernel::Silu | Kernel::SiluMul => 4,
            Kernel::Rope => 28,
        }
    }
}

struct Pipeline {
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pipeline: vk::Pipeline,
}

/// A device buffer plus its memory.
struct Buf {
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
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .push_next(&mut vk13);
        // SAFETY: physical device and create info are valid.
        let device = match unsafe { instance.create_device(physical, &device_info, None) } {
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
            scratch: vec![None, None, None],
            weights: HashMap::new(),
            info,
        };
        if let Err(e) = ctx.setup() {
            ctx.destroy();
            return Err(e);
        }
        tracing::info!(
            "experimental Vulkan compute backend (Phase 1): {}",
            ctx.info
        );
        eprintln!(
            "artificer: experimental Vulkan compute backend (Phase 1): {}",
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
                descriptor_count: 16,
            }];
            let dp = vk::DescriptorPoolCreateInfo::default()
                .max_sets(8)
                .pool_sizes(&sizes);
            self.descriptor_pool = d
                .create_descriptor_pool(&dp, None)
                .map_err(|e| vk_err("create descriptor pool", e))?;
            for k in Kernel::ALL {
                let p = Self::build_pipeline(d, k)?;
                self.pipelines.insert(k, p);
            }
        }
        Ok(())
    }

    unsafe fn build_pipeline(d: &ash::Device, k: Kernel) -> Result<Pipeline> {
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
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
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

    fn create_buf(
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

    fn destroy_buf(&self, b: Buf) {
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

    fn scratch_ensure(&mut self, idx: usize, size: vk::DeviceSize) -> Result<vk::Buffer> {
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
    fn weight(&mut self, bytes: &[u8], ty: TensorType) -> Result<vk::Buffer> {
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
            d.wait_for_fences(&[self.fence], true, 60_000_000_000)
                .map_err(|e| vk_err("wait for fence", e))?;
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

fn f32_bytes(v: &[f32]) -> &[u8] {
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

/// Experimental Vulkan compute backend (Phase 1).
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
    /// build the Phase 1 compute pipelines. Errors are clear and actionable.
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
        self.ctx
            .lock()
            .map_err(|_| CoreError::Backend("Vulkan backend: internal lock poisoned".into()))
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
        let kernel = match ty {
            TensorType::F32 => Kernel::MatvecF32,
            TensorType::Q8_0 => Kernel::MatvecQ8_0,
            TensorType::Q4_K => Kernel::MatvecQ4K,
            TensorType::Q6_K => Kernel::MatvecQ6K,
            _ => return CpuBackend.matmul_vec(weight, ty, k, n, x, out),
        };
        let block_ok = match ty {
            TensorType::Q8_0 => k.is_multiple_of(32),
            TensorType::Q4_K | TensorType::Q6_K => k.is_multiple_of(256),
            _ => true,
        };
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
        push_u32(&mut push, k as u32);
        push_u32(&mut push, n as u32);
        let groups = (n as u32).div_ceil(WORKGROUP_ROWS);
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
        push_u32(&mut push, k as u32);
        push_u32(&mut push, n as u32);
        push_u32(&mut push, rows as u32);
        let groups = ((rows * n) as u32).div_ceil(WORKGROUP_ROWS);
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
        push_u32(&mut push, x.len() as u32);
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
        push_u32(&mut push, x.len() as u32);
        let groups = (x.len() as u32).div_ceil(WORKGROUP_ELEMS);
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
        push_u32(&mut push, gate.len() as u32);
        let groups = (gate.len() as u32).div_ceil(WORKGROUP_ELEMS);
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
            n_heads as u32,
            head_dim as u32,
            n_rot_c as u32,
            pos as u32,
            u32::from(neox),
            u32::from(use_ff),
        ] {
            push_u32(&mut push, v);
        }
        push.extend_from_slice(&freq_base.to_le_bytes());
        let data: Vec<f32> = q_or_k.to_vec();
        let groups = ((n_heads * half) as u32).div_ceil(WORKGROUP_ROWS);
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
