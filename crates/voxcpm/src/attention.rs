//! MiniCPM4 grouped-query attention; cache and RoPE ownership stay in Transformer.
use candle_core::{DType, Result, Tensor};

#[cfg(all(
    test,
    feature = "cuda",
    any(target_os = "windows", target_os = "linux")
))]
pub(crate) mod cuda_tests;

pub(crate) fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    offset: usize,
) -> Result<Tensor> {
    let packed = true;
    #[cfg(all(
        test,
        feature = "cuda",
        any(target_os = "windows", target_os = "linux")
    ))]
    let packed = packed && !cuda_tests::reference_enabled();
    attention_impl(q, k, v, causal, offset, packed)
}

// SDPA aligns the final query with the final key. The explicit mask below
// also supports a query window that ends earlier in the cache.
fn supports_sdpa(q: &Tensor, length: usize, causal: bool, offset: usize) -> bool {
    let [_, _, tokens, width] = *q.dims() else {
        return false;
    };
    if width != 128
        || tokens > length
        || (causal && offset.checked_add(tokens) != Some(length))
        || !matches!(q.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        return false;
    }
    if q.device().is_metal() {
        return true;
    }
    if length > 256 {
        return false;
    }
    #[cfg(feature = "vulkan")]
    if let candle_core::Device::Vulkan(device) = q.device() {
        return device.native_kernels_enabled();
    }
    #[cfg(feature = "rocm")]
    if q.device().is_rocm() {
        return true;
    }
    // Keep the CUDA single-query GEMM and its bit-exact packed-key path.
    q.device().is_cuda() && tokens > 1
}

fn sdpa_input(x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    if x.device().is_vulkan() {
        // Half-precision kernels read pairs. Even a contiguous slice can
        // start on the second half of a word, requiring a fresh allocation.
        let aligned = x.layout().start_offset().is_multiple_of(2)
            && x.stride()[..3]
                .iter()
                .zip(x.dims())
                .all(|(&s, &n)| n == 1 || s.is_multiple_of(2));
        return if x.stride()[3] == 1 && (x.dtype() == DType::F32 || aligned) {
            Ok(x.clone())
        } else {
            x.force_contiguous()
        };
    }
    x.contiguous()
}

fn attention_impl(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    offset: usize,
    packed: bool,
) -> Result<Tensor> {
    let (batch, heads, tokens, width) = q.dims4()?;
    let (kv_batch, kv_heads, length, kv_width) = k.dims4()?;
    if batch == 0
        || heads == 0
        || tokens == 0
        || width == 0
        || length == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || kv_batch != batch
        || kv_width != width
        || v.dims() != k.dims()
    {
        candle_core::bail!("incompatible grouped attention shapes");
    }
    #[cfg(all(
        test,
        feature = "cuda",
        any(target_os = "windows", target_os = "linux")
    ))]
    cuda_tests::capture(q, k, v);
    if [k, v]
        .iter()
        .any(|x| x.dtype() != q.dtype() || !x.device().same_device(q.device()))
    {
        candle_core::bail!("grouped attention requires matching dtypes and devices");
    }
    if supports_sdpa(q, length, causal, offset) {
        return candle_nn::ops::sdpa(
            &sdpa_input(q)?,
            &sdpa_input(k)?,
            &sdpa_input(v)?,
            None,
            causal && tokens > 1,
            (width as f32).sqrt().recip(),
            1.,
        );
    }
    let groups = heads / kv_heads;
    let repeat = |tensor: &Tensor| {
        tensor
            .unsqueeze(2)?
            .broadcast_as((batch, kv_heads, groups, length, width))?
            .reshape((batch, heads, length, width))
    };
    // Preserve GEMM dimensions and arithmetic; only fuse the two key copies.
    // Other devices, prefill and unqualified shapes retain the reference path.
    #[cfg(all(feature = "cuda", target_os = "windows"))]
    let use_packed = packed
        && q.device().is_cuda()
        && tokens == 1
        && heads == 16
        && kv_heads == 2
        && width == 128
        && (2..=512).contains(&length);
    #[cfg(not(all(feature = "cuda", target_os = "windows")))]
    let use_packed = {
        let _ = packed;
        false
    };
    let k = if use_packed {
        k.transpose(2, 3)?
            .unsqueeze(2)?
            .broadcast_as((batch, kv_heads, groups, width, length))?
            .reshape((batch, heads, width, length))?
            .contiguous()?
    } else {
        repeat(k)?.transpose(2, 3)?.contiguous()?
    };
    let v = repeat(v)?;
    let mut scores = (q.contiguous()?.matmul(&k)?.to_dtype(DType::F32)? / (width as f64).sqrt())?;
    if causal && offset < length - 1 {
        let mask: Vec<u8> = (0..tokens)
            .flat_map(|i| (0..length).map(move |j| u8::from(j > offset.saturating_add(i))))
            .collect();
        let mask = Tensor::from_vec(mask, (1, 1, tokens, length), q.device())?
            .broadcast_as(scores.shape())?;
        scores = mask.where_cond(
            &Tensor::full(f32::NEG_INFINITY, scores.shape(), q.device())?,
            &scores,
        )?;
    }
    candle_nn::ops::softmax_last_dim(&scores)?
        .to_dtype(q.dtype())?
        .matmul(&v.contiguous()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    // Only the first key has a nonzero logit and value. A closed-form
    // softmax checks both the scale and the exact number of visible keys.
    fn check_window(
        device: &Device,
        dtype: DType,
        tokens: usize,
        length: usize,
        offset: usize,
    ) -> Result<()> {
        // Start on an odd element to exercise realignment of a contiguous
        // half-precision view. K and V use the model's transposed layout.
        let n = 16 * tokens * 128;
        let q = Tensor::from_vec(vec![0.25f32; n + 1], n + 1, device)?
            .to_dtype(dtype)?
            .narrow(0, 1, n)?
            .reshape((1, 16, tokens, 128))?;
        let mut data = vec![0f32; length * 2 * 128];
        data[..128].fill(0.5);
        data[128..256].fill(-0.5);
        let k = Tensor::from_vec(data, (1, length, 2, 128), device)?
            .to_dtype(dtype)?
            .transpose(1, 2)?;
        let output = attention(&q, &k, &k, true, offset)?;
        assert_eq!(output.dims(), q.dims());
        assert_eq!(output.dtype(), dtype);
        let values = output
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let tol = if dtype == DType::F32 { 1e-5 } else { 5e-4 };
        for (i, row) in values.as_chunks::<128>().0.iter().enumerate() {
            let value: f64 = if i / tokens < 8 { 0.5 } else { -0.5 };
            let first = (0.25 * value * 128f64.sqrt()).exp();
            let others = offset + i % tokens;
            let expected = (value * first / (first + others as f64)) as f32;
            for &actual in row {
                assert!(
                    (actual - expected).abs() < tol,
                    "{dtype:?} length={length} row={i}: {actual} != {expected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn explicit_mask_excludes_future_keys_even_for_a_single_query() -> Result<()> {
        for (tokens, length, offset) in [(1, 9, 2), (3, 9, 2), (3, 257, 254)] {
            check_window(&Device::Cpu, DType::F32, tokens, length, offset)?;
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan hardware with native kernels; no weights"]
    fn vulkan_sdpa_and_reference_match_at_cache_boundaries() -> Result<()> {
        use candle_core::vulkan_backend::shaders;
        let device = Device::new_vulkan(0)?;
        assert!(device.as_vulkan_device()?.native_kernels_enabled());
        for dtype in [DType::F16, DType::F32] {
            for (tokens, length, offset, fused) in [
                (1, 9, 8, true),
                (3, 256, 253, true),
                (3, 257, 254, false),
                (1, 9, 2, false),
            ] {
                let q = Tensor::zeros((1, 16, tokens, 128), dtype, &device)?;
                assert_eq!(supports_sdpa(&q, length, true, offset), fused);
                let before = shaders::sdpa_count();
                check_window(&device, dtype, tokens, length, offset)?;
                if fused {
                    let after = shaders::sdpa_count();
                    assert!(if dtype == DType::F16 {
                        after.0 > before.0
                    } else {
                        after.1 > before.1
                    });
                }
            }
        }
        Ok(())
    }

    #[test]
    fn head_mapping_and_cached_causal_mask() -> Result<()> {
        // Zero logits give a closed-form oracle: mean of visible values.
        // Distinct head/batch constants detect incorrect GQA ordering.
        for batch in [1, 2] {
            for (tokens, offset) in [(1, 0), (1, 5), (3, 0), (3, 5)] {
                let length = offset + tokens;
                let q = Tensor::zeros((batch, 16, tokens, 128), DType::F32, &Device::Cpu)?;
                let k = Tensor::zeros((batch, 2, length, 128), DType::F32, &Device::Cpu)?;
                let data: Vec<f32> = (0..batch)
                    .flat_map(|b| {
                        (0..2).flat_map(move |head| {
                            (0..length).flat_map(move |token| {
                                std::iter::repeat_n((b * 20 + head * 10 + token) as f32, 128)
                            })
                        })
                    })
                    .collect();
                let v = Tensor::from_vec(data, (batch, 2, length, 128), &Device::Cpu)?;
                for causal in [false, true] {
                    let output = attention(&q, &k, &v, causal, offset)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    for b in 0..batch {
                        for head in 0..16 {
                            for row in 0..tokens {
                                let last = if causal { offset + row } else { length - 1 };
                                let expected = (b * 20 + head / 8 * 10) as f32 + last as f32 / 2.0;
                                let start = ((b * 16 + head) * tokens + row) * 128;
                                for &value in &output[start..start + 128] {
                                    assert!((value - expected).abs() <= 1e-5);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
