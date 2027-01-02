#![cfg(all(
    feature = "qwen-vulkan",
    feature = "voxcpm-vulkan",
    feature = "omnivoice-vulkan"
))]

use talechime_backends::{devices::set_host_gpu_probes, omnivoice, qwen, voxcpm};
use talechime_protocol::Device;

#[test]
fn disabled_probes_preserve_cpu_and_compiled_capabilities() {
    set_host_gpu_probes(false, false);
    for (compiled, available) in [
        (qwen::compiled_devices(), qwen::available_devices()),
        (voxcpm::compiled_devices(), voxcpm::available_devices()),
        (
            omnivoice::compiled_devices(),
            omnivoice::available_devices(),
        ),
    ] {
        assert!(compiled.contains(&Device::Vulkan));
        assert!(available.contains(&Device::Cpu));
        assert!(!available.contains(&Device::Vulkan));
        assert!(!available.contains(&Device::Metal));
    }
}
