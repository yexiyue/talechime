//! Explicit device construction. Accelerator requests never silently select CPU.
use crate::Device;

pub fn cuda(index: usize) -> anyhow::Result<Device> {
    #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
    {
        Ok(Device::new_cuda(index)?)
    }
    #[cfg(not(all(feature = "cuda", any(target_os = "windows", target_os = "linux"))))]
    anyhow::bail!("CUDA is not compiled for this platform (device {index})");
}

pub fn metal(index: usize) -> anyhow::Result<Device> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        Ok(Device::new_metal(index)?)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    anyhow::bail!("Metal is not compiled for this platform (device {index})");
}

/// Open a hardware Vulkan device by ordinal. Software drivers are rejected.
pub fn vulkan(index: usize) -> anyhow::Result<Device> {
    #[cfg(feature = "vulkan")]
    {
        let device = Device::new_vulkan(index)?;
        validate_device(&device)?;
        Ok(device)
    }
    #[cfg(not(feature = "vulkan"))]
    anyhow::bail!("Vulkan is not compiled for this platform (device {index})");
}

// Callers may supply a Candle device from another model in the same process.
pub(crate) fn validate_device(device: &Device) -> anyhow::Result<()> {
    match device {
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => Ok(()),
        Device::Cpu | Device::Cuda(_) | Device::Metal(_) => Ok(()),
        #[cfg(feature = "vulkan")]
        Device::Vulkan(gpu) => {
            anyhow::ensure!(
                !gpu.is_cpu_device(),
                "Vulkan device {} is a software CPU implementation",
                gpu.ordinal()
            );
            Ok(())
        }
        #[allow(unreachable_patterns)] // Candle features are unified across model crates.
        _ => anyhow::bail!("device is not enabled for Qwen3-TTS"),
    }
}

/// Opportunistic library-level selection; worker Auto uses measured calibration.
pub fn auto_device() -> anyhow::Result<Device> {
    if let Ok(device) = cuda(0) {
        return Ok(device);
    }
    if let Ok(device) = metal(0) {
        return Ok(device);
    }
    Ok(Device::Cpu)
}

/// Explicit accelerator names return initialization errors without CPU fallback.
pub fn parse_device(name: &str) -> anyhow::Result<Device> {
    let name = name.to_ascii_lowercase();
    match name.as_str() {
        "cpu" => Ok(Device::Cpu),
        "auto" => auto_device(),
        "cuda" => cuda(0),
        "metal" => metal(0),
        #[cfg(feature = "rocm")]
        "rocm" => Ok(Device::new_rocm(0)?),
        #[cfg(feature = "rocm")]
        name if name.starts_with("rocm:") => Ok(Device::new_rocm(name[5..].parse()?)?),
        "vulkan" => vulkan(0),
        name if name.starts_with("cuda:") => cuda(name[5..].parse()?),
        name if name.starts_with("vulkan:") => vulkan(name[7..].parse()?),
        _ => anyhow::bail!(
            "unknown device '{name}'; expected auto, cpu, cuda, cuda:N, metal, vulkan or vulkan:N"
        ),
    }
}

/// Human-readable label for a [`Device`].
pub fn device_info(device: &Device) -> String {
    match device {
        Device::Cpu => "CPU".to_string(),
        Device::Cuda(_) => "CUDA".to_string(),
        Device::Metal(_) => "Metal".to_string(),
        #[cfg(feature = "vulkan")]
        Device::Vulkan(_) => "Vulkan".to_string(),
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => "ROCm".into(),
        #[allow(unreachable_patterns)]
        _ => "Unsupported".to_string(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn invalid_device_names_are_rejected() {
        assert!(super::parse_device("cudafoo").is_err());
        assert!(super::parse_device("cuda:invalid").is_err());
        for name in [
            "vulkanfoo",
            "vulkan:",
            "vulkan:-1",
            "vulkan:1:2",
            "vulkan:invalid",
        ] {
            assert!(super::parse_device(name).is_err(), "{name}");
        }
    }

    #[cfg(not(feature = "vulkan"))]
    #[test]
    fn vulkan_names_preserve_the_requested_index_when_disabled() {
        for (name, index) in [("Vulkan", 0), ("VULKAN:3", 3)] {
            let error = super::parse_device(name).unwrap_err().to_string();
            assert_eq!(error, super::vulkan(index).unwrap_err().to_string());
            assert!(error.contains("not compiled"));
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn explicit_vulkan_requires_hardware_and_never_falls_back() -> anyhow::Result<()> {
        assert!(super::parse_device(&format!("vulkan:{}", usize::MAX)).is_err());
        let probe = super::Device::new_vulkan(0);
        for name in ["Vulkan", "VULKAN:0"] {
            let result = super::parse_device(name);
            match &probe {
                Ok(super::Device::Vulkan(gpu)) if gpu.is_cpu_device() => {
                    assert!(result.unwrap_err().to_string().contains("software"));
                }
                Ok(super::Device::Vulkan(_)) => {
                    let device = result?;
                    assert_eq!(device.as_vulkan_device()?.ordinal(), 0);
                    assert_eq!(super::device_info(&device), "Vulkan");
                }
                _ => assert!(result.is_err()),
            }
        }
        Ok(())
    }

    #[test]
    fn unavailable_accelerators_never_return_cpu() {
        #[cfg(not(all(feature = "cuda", any(target_os = "windows", target_os = "linux"))))]
        assert!(super::cuda(0).is_err());
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        assert!(super::metal(0).is_err());
    }
}
