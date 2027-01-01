use super::*;

// A fixed-shape F16 matmul for isolated device checks.
fn sync_probe_canary(device: &Device) -> Option<(Tensor, Tensor)> {
    // This GPU canary uses F16, which CPU Accelerate matmul does not support.
    if device.is_cpu() {
        return None;
    }
    let lhs = Tensor::rand(0f32, 1f32, (300, 1024), device)
        .ok()?
        .to_dtype(DType::F16)
        .ok()?;
    let rhs = Tensor::rand(0f32, 1f32, (1024, 1024), device)
        .ok()?
        .to_dtype(DType::F16)
        .ok()?;
    Some((lhs, rhs))
}

#[test]
fn cpu_canary_skips_unsupported_f16_gemm() {
    assert!(sync_probe_canary(&Device::Cpu).is_none());
}

#[test]
#[cfg(all(feature = "metal", target_os = "macos"))]
fn canaries_belong_to_their_own_device_instances() -> Result<()> {
    let first = Device::new_metal(0)?;
    let second = Device::new_metal(0)?;
    for device in [&first, &second] {
        let (lhs, rhs) = sync_probe_canary(device).expect("Metal canary");
        assert!(lhs.device().same_device(device));
        assert!(rhs.device().same_device(device));
        lhs.matmul(&rhs)?;
        device.synchronize()?;
    }
    Ok(())
}
