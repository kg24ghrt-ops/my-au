//! Vulkan 1.1 compute validation harness (Phase B).
//! Headless compute: instance + device + compute queue, no surface/swapchain.
//! Actual GPU arithmetic is validated against a CPU reference.

use ash::vk;
use std::ffi::CStr;

macro_rules! cstr {
    ($s:literal) => {
        std::ffi::CString::new($s).unwrap()
    };
}

pub struct VulkanContext {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub device: ash::Device,
    pub queue: ash::vk::Queue,
    pub queue_family: u32,
    pub physical_device: ash::vk::PhysicalDevice,
}

impl VulkanContext {
    pub fn new() -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| format!("failed to load Vulkan entry: {}", e))?;
        let app_name = cstr!("pocketmind-m1");
        let app_info = vk::ApplicationInfo {
            p_application_name: app_name.as_ptr(),
            p_engine_name: app_name.as_ptr(),
            api_version: vk::API_VERSION_1_1,
            ..Default::default()
        };
        let create_info = vk::InstanceCreateInfo {
            p_application_info: &app_info,
            ..Default::default()
        };
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| format!("failed to create Vulkan instance: {:?}", e))?;

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("failed to enumerate physical devices: {:?}", e))?;
        if physical_devices.is_empty() {
            return Err("no Vulkan physical devices found".into());
        }

        let mut selected = None;
        for pd in &physical_devices {
            let props = unsafe { instance.get_physical_device_properties(*pd) };
            if props.api_version >= vk::API_VERSION_1_1 {
                selected = Some(*pd);
                let major = (props.api_version >> 22) & 0x3ff;
                let minor = (props.api_version >> 12) & 0x3ff;
                let patch = props.api_version & 0xfff;
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
                eprintln!(
                    "[vulkan] device: {} (API {}.{}.{})",
                    name, major, minor, patch
                );
                break;
            }
        }
        let physical_device = selected.ok_or_else(|| "no Vulkan 1.1+ device found".to_string())?;

        let queue_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let queue_family = queue_props
            .iter()
            .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| "no compute queue family".to_string())?
            as u32;
        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo {
            queue_family_index: queue_family,
            queue_count: 1,
            p_queue_priorities: priorities.as_ptr(),
            ..Default::default()
        };
        let device_create_info = vk::DeviceCreateInfo {
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_info,
            ..Default::default()
        };
        let device = unsafe { instance.create_device(physical_device, &device_create_info, None) }
            .map_err(|e| format!("failed to create logical device: {:?}", e))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        Ok(Self {
            entry,
            instance,
            device,
            queue,
            queue_family,
            physical_device,
        })
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
        }
        unsafe {
            self.instance.destroy_instance(None);
        }
    }
}

/// Run element-wise GPU compute (`out = a * b + c`) and compare to CPU.
pub fn validate_elementwise() -> Result<f32, String> {
    let ctx = VulkanContext::new()?;
    let n: usize = 1024;
    let size = (n * std::mem::size_of::<f32>()) as u64;

    let h_a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5).collect();
    let h_b: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25).collect();
    let h_c: f32 = 1.5;
    let h_ref: Vec<f32> = h_a
        .iter()
        .zip(h_b.iter())
        .map(|(a, b)| a * b + h_c)
        .collect();

    let buf_create = |usage: vk::BufferUsageFlags| vk::BufferCreateInfo {
        size,
        usage,
        sharing_mode: vk::SharingMode::EXCLUSIVE,
        ..Default::default()
    };
    let mem_props = unsafe {
        ctx.instance
            .get_physical_device_memory_properties(ctx.physical_device)
    };

    let alloc = |usage: vk::BufferUsageFlags,
                 data: &[f32]|
     -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let buf = unsafe { ctx.device.create_buffer(&buf_create(usage), None) }
            .map_err(|e| format!("create buffer: {:?}", e))?;
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buf) };
        let mt = find_memory_type(
            &mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .ok_or_else(|| "no host-visible memory type".to_string())?;
        let alloc_info = vk::MemoryAllocateInfo {
            allocation_size: req.size,
            memory_type_index: mt,
            ..Default::default()
        };
        let mem = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
            .map_err(|e| format!("allocate memory: {:?}", e))?;
        unsafe { ctx.device.bind_buffer_memory(buf, mem, 0) }
            .map_err(|e| format!("bind buffer: {:?}", e))?;
        unsafe {
            let ptr = ctx
                .device
                .map_memory(mem, 0, req.size, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("map memory: {:?}", e))?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut f32, data.len());
            ctx.device.unmap_memory(mem);
        }
        Ok((buf, mem))
    };

    let (buf_a, mem_a) = alloc(
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        &h_a,
    )?;
    let (buf_b, mem_b) = alloc(
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        &h_b,
    )?;
    let (buf_out, mem_out) = alloc(
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        &vec![0.0f32; n],
    )?;
    let (buf_c, mem_c) = alloc(
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        &[h_c],
    )?;

    let bindings = [
        vk::DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            ..Default::default()
        },
        vk::DescriptorSetLayoutBinding {
            binding: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            ..Default::default()
        },
        vk::DescriptorSetLayoutBinding {
            binding: 2,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            ..Default::default()
        },
        vk::DescriptorSetLayoutBinding {
            binding: 3,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            ..Default::default()
        },
    ];
    let layout_info = vk::DescriptorSetLayoutCreateInfo {
        binding_count: bindings.len() as u32,
        p_bindings: bindings.as_ptr(),
        ..Default::default()
    };
    let dsl = unsafe { ctx.device.create_descriptor_set_layout(&layout_info, None) }
        .map_err(|e| format!("create descriptor set layout: {:?}", e))?;
    let set_layouts = [dsl];
    let pipe_layout_info = vk::PipelineLayoutCreateInfo {
        set_layout_count: 1,
        p_set_layouts: set_layouts.as_ptr(),
        ..Default::default()
    };
    let pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&pipe_layout_info, None) }
        .map_err(|e| format!("create pipeline layout: {:?}", e))?;

    let spirv = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/compute.spv"));
    let shader_module = create_shader_module(&ctx.device, spirv)?;
    let main_name = cstr!("main");
    let stage = vk::PipelineShaderStageCreateInfo {
        stage: vk::ShaderStageFlags::COMPUTE,
        module: shader_module,
        p_name: main_name.as_ptr(),
        ..Default::default()
    };
    let info = vk::ComputePipelineCreateInfo {
        stage,
        layout: pipeline_layout,
        ..Default::default()
    };
    let pipelines = unsafe {
        ctx.device.create_compute_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&info),
            None,
        )
    }
    .map_err(|e| format!("create compute pipeline: {:?}", e.1))?;
    let pipeline = pipelines[0];

    let pool_sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: 4,
    }];
    let pool_info = vk::DescriptorPoolCreateInfo {
        max_sets: 1,
        pool_size_count: 1,
        p_pool_sizes: pool_sizes.as_ptr(),
        ..Default::default()
    };
    let pool = unsafe { ctx.device.create_descriptor_pool(&pool_info, None) }
        .map_err(|e| format!("create descriptor pool: {:?}", e))?;
    let set_layouts2 = [dsl];
    let alloc_info = vk::DescriptorSetAllocateInfo {
        descriptor_pool: pool,
        descriptor_set_count: 1,
        p_set_layouts: set_layouts2.as_ptr(),
        ..Default::default()
    };
    let sets = unsafe { ctx.device.allocate_descriptor_sets(&alloc_info) }
        .map_err(|e| format!("allocate descriptor sets: {:?}", e))?;
    let set = sets[0];
    let bi_a = [vk::DescriptorBufferInfo {
        buffer: buf_a,
        offset: 0,
        range: size,
    }];
    let bi_b = [vk::DescriptorBufferInfo {
        buffer: buf_b,
        offset: 0,
        range: size,
    }];
    let bi_out = [vk::DescriptorBufferInfo {
        buffer: buf_out,
        offset: 0,
        range: size,
    }];
    let bi_c = [vk::DescriptorBufferInfo {
        buffer: buf_c,
        offset: 0,
        range: std::mem::size_of::<f32>() as u64,
    }];
    let writes = [
        vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            p_buffer_info: bi_a.as_ptr(),
            ..Default::default()
        },
        vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 1,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            p_buffer_info: bi_b.as_ptr(),
            ..Default::default()
        },
        vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 2,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            p_buffer_info: bi_out.as_ptr(),
            ..Default::default()
        },
        vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 3,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            p_buffer_info: bi_c.as_ptr(),
            ..Default::default()
        },
    ];
    unsafe {
        ctx.device.update_descriptor_sets(&writes, &[]);
    }

    let cmd_pool_info = vk::CommandPoolCreateInfo {
        flags: vk::CommandPoolCreateFlags::TRANSIENT,
        queue_family_index: ctx.queue_family,
        ..Default::default()
    };
    let cmd_pool = unsafe { ctx.device.create_command_pool(&cmd_pool_info, None) }
        .map_err(|e| format!("create command pool: {:?}", e))?;
    let cmd_info = vk::CommandBufferAllocateInfo {
        command_pool: cmd_pool,
        level: vk::CommandBufferLevel::PRIMARY,
        command_buffer_count: 1,
        ..Default::default()
    };
    let cbs = unsafe { ctx.device.allocate_command_buffers(&cmd_info) }
        .map_err(|e| format!("allocate command buffers: {:?}", e))?;
    let cb = cbs[0];
    let begin = vk::CommandBufferBeginInfo {
        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        ..Default::default()
    };
    unsafe { ctx.device.begin_command_buffer(cb, &begin) }
        .map_err(|e| format!("begin command buffer: {:?}", e))?;
    unsafe {
        ctx.device
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        ctx.device.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout,
            0,
            std::slice::from_ref(&set),
            &[],
        );
        ctx.device.cmd_dispatch(cb, ((n + 255) / 256) as u32, 1, 1);
        ctx.device
            .end_command_buffer(cb)
            .map_err(|e| format!("end command buffer: {:?}", e))?;
    }
    let submit_bufs = std::slice::from_ref(&cb);
    let submit = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: submit_bufs.as_ptr(),
        ..Default::default()
    };
    unsafe {
        ctx.device
            .queue_submit(ctx.queue, std::slice::from_ref(&submit), vk::Fence::null())
    }
    .map_err(|e| format!("queue submit: {:?}", e))?;
    unsafe { ctx.device.queue_wait_idle(ctx.queue) }
        .map_err(|e| format!("queue wait idle: {:?}", e))?;

    let mut h_out = vec![0.0f32; n];
    unsafe {
        let ptr = ctx
            .device
            .map_memory(mem_out, 0, size, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("map output memory: {:?}", e))?;
        std::ptr::copy_nonoverlapping(ptr as *const f32, h_out.as_mut_ptr(), n);
        ctx.device.unmap_memory(mem_out);
    }

    unsafe {
        ctx.device.destroy_command_pool(cmd_pool, None);
    }
    unsafe {
        ctx.device.destroy_descriptor_pool(pool, None);
    }
    unsafe {
        ctx.device.destroy_pipeline(pipeline, None);
    }
    unsafe {
        ctx.device.destroy_pipeline_layout(pipeline_layout, None);
    }
    unsafe {
        ctx.device.destroy_descriptor_set_layout(dsl, None);
    }
    unsafe {
        ctx.device.destroy_shader_module(shader_module, None);
    }
    unsafe {
        ctx.device.destroy_buffer(buf_a, None);
        ctx.device.free_memory(mem_a, None);
    }
    unsafe {
        ctx.device.destroy_buffer(buf_b, None);
        ctx.device.free_memory(mem_b, None);
    }
    unsafe {
        ctx.device.destroy_buffer(buf_out, None);
        ctx.device.free_memory(mem_out, None);
    }
    unsafe {
        ctx.device.destroy_buffer(buf_c, None);
        ctx.device.free_memory(mem_c, None);
    }

    let mut max_diff = 0.0f32;
    for i in 0..n {
        let diff = (h_out[i] - h_ref[i]).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    eprintln!("[vulkan] elementwise max diff vs CPU: {}", max_diff);
    Ok(max_diff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_elementwise_matches_cpu() {
        let max_diff = validate_elementwise().expect("vulkan validation should run on this device");
        assert!(
            max_diff < 1e-4,
            "vulkan/CPU mismatch too large: {}",
            max_diff
        );
    }
}

fn create_shader_module(
    device: &ash::Device,
    spirv: &[u8],
) -> Result<ash::vk::ShaderModule, String> {
    let info = vk::ShaderModuleCreateInfo {
        code_size: spirv.len(),
        p_code: spirv.as_ptr() as *const u32,
        ..Default::default()
    };
    unsafe { device.create_shader_module(&info, None) }
        .map_err(|e| format!("create shader module: {:?}", e))
}

fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|i| {
        (type_bits & (1 << i)) != 0
            && (props.memory_types[*i as usize].property_flags & flags) == flags
    })
}
