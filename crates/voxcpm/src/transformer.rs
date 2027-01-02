//! MiniCPM4 shared by the global, residual and local networks.
use crate::attention::attention;
use crate::weights::{Linear, Weights};
use candle_core::{DType, Module, Result, Tensor, quantized::QMatMul};
use candle_nn::fused::{RotaryTable, SwiGluProjection};

enum FeedForward {
    Packed(SwiGluProjection),
    Separate(Linear, Linear),
}
impl FeedForward {
    fn new(gate: Linear, up: Linear) -> Result<Self> {
        // Select per pair: a GGUF can contain both Q8_0 and dense layers.
        // Never dequantize a projection to make it eligible for packing.
        if let (QMatMul::Tensor(g), QMatMul::Tensor(u)) = (&gate.mat, &up.mat)
            && gate.bias.is_none()
            && up.bias.is_none()
            && !g.track_op()
            && !u.track_op()
        {
            return Ok(Self::Packed(SwiGluProjection::new(g, u)?));
        }
        Ok(Self::Separate(gate, up))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Packed(proj) => proj.forward(x),
            Self::Separate(g, u) => candle_nn::ops::silu_mul(&g.forward(x)?, &u.forward(x)?),
        }
    }
}

fn on_vulkan(_x: &Tensor) -> bool {
    #[cfg(feature = "vulkan")]
    {
        _x.device().is_vulkan()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        false
    }
}

enum KeyValue {
    Separate(Linear, Linear),
    Packed(Linear),
}

impl KeyValue {
    fn new(k: Linear, v: Linear) -> Result<Self> {
        // Equal widths keep the same split-K partition count (16) on Vulkan.
        if let (QMatMul::Tensor(a), QMatMul::Tensor(b)) = (&k.mat, &v.mat)
            && on_vulkan(a)
            && a.dtype() == DType::F16
            && b.dtype() == DType::F16
            && a.dims() == b.dims()
            && a.dim(0)? == 256
            && !a.track_op()
            && !b.track_op()
            && k.bias.is_none()
            && v.bias.is_none()
        {
            return Ok(Self::Packed(Linear {
                mat: QMatMul::Tensor(Tensor::cat(&[a, b], 0)?),
                bias: None,
            }));
        }
        Ok(Self::Separate(k, v))
    }
    fn forward(&self, h: &Tensor) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Separate(k, v) => Ok((k.forward(h)?, v.forward(h)?)),
            Self::Packed(kv) => {
                let y = kv.forward(h)?;
                Ok((y.narrow(2, 0, 256)?, y.narrow(2, 256, 256)?))
            }
        }
    }
}

struct Layer {
    norm: Tensor,
    q: Linear,
    kv: KeyValue,
    o: Linear,
    ffn_norm: Tensor,
    ffn: FeedForward,
    down: Linear,
}
pub(crate) struct Transformer {
    layers: Vec<Layer>,
    norm: Tensor,
    rope: Option<RotaryTable>,
    causal: bool,
    eps: f64,
}
pub(crate) struct Cache {
    kv: Vec<Option<(Tensor, Tensor)>>,
    position: usize,
    limit: usize,
}
impl Cache {
    pub fn new(layers: usize, limit: usize) -> Self {
        Self {
            kv: vec![None; layers],
            position: 0,
            limit,
        }
    }

    fn checked_end(&self, count: usize) -> Result<usize> {
        match self.position.checked_add(count) {
            Some(end) if count > 0 && end <= self.limit => Ok(end),
            _ => candle_core::bail!("Transformer context limit exceeded"),
        }
    }

    // Only the live prefix is visible to attention. The caller advances the
    // cursor once all layers succeed and drops this request's cache on error.
    fn append_preallocated(
        &mut self,
        layer: usize,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (batch, heads, count, width) = k.dims4()?;
        let end = self.checked_end(count)?;
        if v.dims() != k.dims() || v.dtype() != k.dtype() || !v.device().same_device(k.device()) {
            candle_core::bail!("incompatible key/value append");
        }
        let slot = &mut self.kv[layer];
        let offset = self.position;
        if slot.as_ref().is_none_or(|(old, _)| old.dims()[2] < end) {
            let cap = end
                .checked_next_power_of_two()
                .unwrap_or(self.limit)
                .min(self.limit);
            let shape = (batch, heads, cap, width);
            let keys = Tensor::zeros(shape, k.dtype(), k.device())?;
            let values = Tensor::zeros(shape, v.dtype(), v.device())?;
            if let Some((old_k, old_v)) = slot.as_ref() {
                keys.slice_set(&old_k.narrow(2, 0, offset)?.contiguous()?, 2, 0)?;
                values.slice_set(&old_v.narrow(2, 0, offset)?.contiguous()?, 2, 0)?;
            }
            *slot = Some((keys, values));
        }
        let (keys, values) = slot.as_ref().expect("initialized cache");
        keys.slice_set(&k.contiguous()?, 2, offset)?;
        values.slice_set(&v.contiguous()?, 2, offset)?;
        Ok((keys.narrow(2, 0, end)?, values.narrow(2, 0, end)?))
    }
}

fn norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    candle_nn::ops::rms_norm(&x.contiguous()?, w, eps as f32)
}

fn fused_residual(
    _x: &Tensor,
    _y: &Tensor,
    _w: &Tensor,
    _eps: f64,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(feature = "vulkan")]
    if on_vulkan(_x) {
        return candle_core::vulkan_backend::shaders::try_residual_norm(_y, _x, _w, _eps as f32);
    }
    #[cfg(feature = "rocm")]
    if _x.device().is_rocm() {
        return candle_core::rocm_backend::fused::residual_norm(_y, _x, _w, _eps as f32);
    }
    Ok(None)
}

fn residual_norm(x: &Tensor, y: &Tensor, w: &Tensor, eps: f64) -> Result<(Tensor, Tensor)> {
    if let Some(pair) = fused_residual(x, y, w, eps)? {
        return Ok(pair);
    }
    let sum = (x + y)?;
    let h = norm(&sum, w, eps)?;
    Ok((sum, h))
}

fn rotary_angles(factors: &Tensor) -> Result<Tensor> {
    let freq: Vec<f32> = (0..64)
        .map(|i| 10000f64.powf(-((2 * i) as f64) / 128.0) as f32)
        .collect();
    let f = Tensor::from_vec(freq, (1, 64), factors.device())?
        .broadcast_div(&factors.to_dtype(DType::F32)?.reshape((1, 64))?)?;
    let positions = Tensor::arange(0u32, 4096u32, factors.device())?
        .to_dtype(DType::F32)?
        .unsqueeze(1)?;
    positions.matmul(&f)
}

fn rotary_table(factors: &Tensor) -> Result<RotaryTable> {
    let angles = rotary_angles(factors)?;
    RotaryTable::new(&angles.cos()?, &angles.sin()?)
}

impl Transformer {
    pub fn load(
        w: &mut Weights,
        prefix: &str,
        count: usize,
        norm_name: &str,
        rope: Option<Tensor>,
        causal: bool,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let p = format!("{prefix}blk.{i}");
            layers.push(Layer {
                norm: w.tensor(&format!("{p}.attn_norm.weight"))?,
                q: w.linear(&format!("{p}.attn_q"), false)?,
                kv: KeyValue::new(
                    w.linear(&format!("{p}.attn_k"), false)?,
                    w.linear(&format!("{p}.attn_v"), false)?,
                )?,
                o: w.linear(&format!("{p}.attn_output"), false)?,
                ffn_norm: w.tensor(&format!("{p}.ffn_norm.weight"))?,
                ffn: FeedForward::new(
                    w.linear(&format!("{p}.ffn_gate"), false)?,
                    w.linear(&format!("{p}.ffn_up"), false)?,
                )?,
                down: w.linear(&format!("{p}.ffn_down"), false)?,
            });
        }
        Ok(Self {
            layers,
            norm: w.tensor(norm_name)?,
            rope: rope.as_ref().map(rotary_table).transpose()?,
            causal,
            eps: 1e-5,
        })
    }
    pub fn cache(&self, limit: usize) -> Cache {
        Cache::new(self.layers.len(), limit)
    }
    pub fn forward(
        &self,
        input: &Tensor,
        mut cache: Option<&mut Cache>,
        cancel: &impl Fn() -> bool,
    ) -> Result<Tensor> {
        let (b, t, _) = input.dims3()?;
        let offset = cache.as_ref().map_or(0, |c| c.position);
        if let Some(c) = cache.as_ref() {
            c.checked_end(t)?;
        }
        let mut x = input.clone();
        let mut normalized = None;
        for (index, l) in self.layers.iter().enumerate() {
            if cancel() {
                candle_core::bail!("generation cancelled");
            }
            let h = match normalized.take() {
                Some(h) => h,
                None => norm(&x, &l.norm, self.eps)?,
            };
            let q = l.q.forward(&h)?.reshape((b, t, 16, 128))?.transpose(1, 2)?;
            let (k, v) = l.kv.forward(&h)?;
            let k = k.reshape((b, t, 2, 128))?.transpose(1, 2)?;
            let v = v.reshape((b, t, 2, 128))?.transpose(1, 2)?;
            let (q, k) = match &self.rope {
                Some(rope) => rope.apply_qk_f32(&q, &k, offset)?,
                None => (q, k),
            };
            let (k, v) = match cache.as_mut() {
                #[cfg(feature = "rocm")]
                Some(c) if k.device().is_rocm() => c.append_preallocated(index, &k, &v)?,
                Some(c) if on_vulkan(&k) => c.append_preallocated(index, &k, &v)?,
                Some(c) => {
                    let pair = match &c.kv[index] {
                        Some((oldk, oldv)) => {
                            (Tensor::cat(&[oldk, &k], 2)?, Tensor::cat(&[oldv, &v], 2)?)
                        }
                        None => (k, v),
                    };
                    c.kv[index] = Some(pair.clone());
                    pair
                }
                None => (k, v),
            };
            let attended = attention(&q, &k, &v, self.causal, offset)?
                .transpose(1, 2)?
                .reshape((b, t, 2048))?;
            let (residual, hidden) =
                residual_norm(&x, &l.o.forward(&attended)?, &l.ffn_norm, self.eps)?;
            let down = l.down.forward(&l.ffn.forward(&hidden)?)?;
            let next = self
                .layers
                .get(index + 1)
                .map_or(&self.norm, |layer| &layer.norm);
            if let Some((sum, h)) = fused_residual(&residual, &down, next, self.eps)? {
                x = sum;
                normalized = Some(h);
            } else {
                x = (&residual + &down)?;
            }
        }
        let output = normalized.map_or_else(|| norm(&x, &self.norm, self.eps), Ok)?;
        if let Some(c) = cache {
            c.position += t;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{
        Device,
        quantized::{GgmlDType, QTensor},
    };

    fn check_kv_append(device: &Device) -> Result<()> {
        let mut cache = Cache::new(2, 7);
        let data = Tensor::arange(0f32, 56., device)?
            .reshape((1, 7, 2, 4))?
            .transpose(1, 2)?;
        let values = (data.clone() + 100.)?;
        let flat = |x: Tensor| x.contiguous()?.flatten_all()?.to_vec1::<f32>();
        for count in [3, 1, 2, 1] {
            let end = cache.checked_end(count)?;
            for layer in 0..2 {
                let (k, v) = cache.append_preallocated(
                    layer,
                    &data.narrow(2, cache.position, count)?,
                    &values.narrow(2, cache.position, count)?,
                )?;
                assert_eq!(k.dims(), &[1, 2, end, 4]);
                assert_eq!(flat(k)?, flat(data.narrow(2, 0, end)?)?);
                assert_eq!(flat(v)?, flat(values.narrow(2, 0, end)?)?);
            }
            cache.position = end;
        }
        let extra = data.narrow(2, 0, 1)?;
        assert!(cache.append_preallocated(0, &extra, &extra).is_err());
        assert!(cache.checked_end(usize::MAX).is_err());
        assert_eq!(flat(cache.kv[0].as_ref().unwrap().0.clone())?, flat(data)?);
        Ok(())
    }

    #[test]
    fn kv_growth_keeps_prefix_excludes_spare_rows_and_checks_limit() -> Result<()> {
        check_kv_append(&Device::Cpu)
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan hardware, no model files"]
    fn vulkan_kv_growth_matches_strided_source() -> Result<()> {
        check_kv_append(&crate::vulkan_device(0)?)
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn vulkan_packed_kv_keeps_rows_and_heads() -> Result<()> {
        let dev = Device::new_vulkan(0)?;
        let dense = |sign: f32| -> Result<Linear> {
            let w = Tensor::from_vec(
                (0..256 * 512)
                    .map(|i| sign * ((i % 13) as f32 - 6.) / 64.)
                    .collect(),
                (256, 512),
                &dev,
            )?
            .to_dtype(DType::F16)?;
            Ok(Linear {
                mat: QMatMul::Tensor(w),
                bias: None,
            })
        };
        let kv = KeyValue::new(dense(1.)?, dense(-1.)?)?;
        assert!(matches!(kv, KeyValue::Packed(_)));
        let x = Tensor::from_vec(
            (0..6 * 512).map(|i| ((i % 17) as f32 - 8.) / 32.).collect(),
            (1, 6, 512),
            &dev,
        )?
        .to_dtype(DType::F16)?;
        let (k, v) = kv.forward(&x)?;
        for (actual, sign) in [(k, 1.), (v, -1.)] {
            let expected = dense(sign)?.forward(&x)?;
            let values = |y: Tensor| {
                y.reshape((1, 6, 2, 128))?
                    .contiguous()?
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()
            };
            assert_eq!(values(actual)?, values(expected)?);
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn vulkan_residual_preserves_half_rounding() -> Result<()> {
        let dev = Device::new_vulkan(0)?;
        let tensor = |seed: usize| {
            Tensor::from_vec(
                (0..6 * 2048)
                    .map(|i| ((i * seed % 67) as f32 - 32.) / 37.)
                    .collect::<Vec<_>>(),
                (1, 6, 2048),
                &dev,
            )?
            .to_dtype(DType::F16)
        };
        let x = tensor(13)?;
        let y = tensor(7)?;
        let w = Tensor::ones(2048, DType::F16, &dev)?;
        let (sum, h) = fused_residual(&x, &y, &w, 1e-5)?.expect("fused path");
        let expected = (&x + &y)?;
        let r = norm(&expected, &w, 1e-5)?;
        let values = |t: Tensor| t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>();
        assert_eq!(values(sum)?, values(expected)?);
        assert_eq!(values(h)?, values(r)?);
        Ok(())
    }

    #[test]
    fn swiglu_preserves_quantized_mixed_and_biased_projections() -> Result<()> {
        // One nonzero entry per row, with an exactly representable Q8 scale.
        // The independent scalar oracle applies both biases before SiLU * up.
        let peak = 127.0f32 / 128.0;
        let input = Tensor::from_vec(
            [peak, -peak].into_iter().flat_map(|v| [v; 64]).collect(),
            (1, 2, 64),
            &Device::Cpu,
        )?;
        let linear = |sign: f32, quantized: bool, bias: Option<f32>| -> Result<Linear> {
            let mut values = vec![0f32; 2 * 64];
            values[0] = sign * peak;
            values[127] = -sign * peak;
            let w = Tensor::from_vec(values, (2, 64), &Device::Cpu)?;
            let mat = if quantized {
                QMatMul::QTensor(QTensor::quantize(&w, GgmlDType::Q8_0)?.into())
            } else {
                QMatMul::Tensor(w)
            };
            let bias = bias
                .map(|v| Tensor::new(&[v, v], &Device::Cpu))
                .transpose()?;
            Ok(Linear { mat, bias })
        };
        for (q_gate, q_up, gate_bias, up_bias) in [
            (false, false, None, None),
            (true, true, None, None),
            (true, false, None, None),
            (false, true, None, None),
            (false, false, Some(0.5), None),
            (false, false, None, Some(-0.25)),
        ] {
            let ffn =
                FeedForward::new(linear(1., q_gate, gate_bias)?, linear(-1., q_up, up_bias)?)?;
            assert_eq!(
                matches!(ffn, FeedForward::Packed(_)),
                !q_gate && !q_up && gate_bias.is_none() && up_bias.is_none()
            );
            let output = ffn.forward(&input)?;
            assert_eq!(output.dims(), [1, 2, 2]);
            let values = output.flatten_all()?.to_vec1::<f32>()?;
            for (actual, sign) in values.into_iter().zip([1., -1., -1., 1.]) {
                let dot = sign * peak * peak;
                let gate = dot + gate_bias.unwrap_or_default();
                let up = -dot + up_bias.unwrap_or_default();
                let expected = gate / (1. + (-gate).exp()) * up;
                assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
            }
        }
        Ok(())
    }

    #[test]
    fn joint_rotation_matches_split_half_formula_at_cache_offset() -> Result<()> {
        let factors: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 * 0.05).collect();
        let factors = Tensor::from_slice(&factors, 64, &Device::Cpu)?;
        let table = rotary_table(&factors)?;
        let offset = 5;
        // Reuse the CPU trigonometric implementation (Accelerate or scalar)
        // so the comparison isolates rotation, head placement and rounding.
        let angles = rotary_angles(&factors)?;
        let cos = angles.cos()?.narrow(0, offset, 3)?;
        let sin = angles.sin()?.narrow(0, offset, 3)?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let projection = |heads: usize, seed: usize| {
                let values = (0..3 * heads * 128)
                    .map(|i| (((i + seed) % 37) as f32 - 18.0) / 7.0)
                    .collect();
                Tensor::from_vec(values, (1, 3, heads, 128), &Device::Cpu)?
                    .to_dtype(dtype)?
                    .transpose(1, 2)
            };
            let q = projection(16, 0)?;
            let k = projection(2, 13)?;
            let (rq, rk) = table.apply_qk_f32(&q, &k, offset)?;
            for (input, rotated) in [(q, rq), (k, rk)] {
                assert_eq!(rotated.dims(), input.dims());
                assert_eq!(rotated.dtype(), dtype);
                let f = input.to_dtype(DType::F32)?;
                let a = f.narrow(3, 0, 64)?;
                let b = f.narrow(3, 64, 64)?;
                let left = (a.broadcast_mul(&cos)? - b.broadcast_mul(&sin)?)?;
                let right = (b.broadcast_mul(&cos)? + a.broadcast_mul(&sin)?)?;
                let expected = Tensor::cat(&[left, right], 3)?.to_dtype(dtype)?;
                let values = |x: Tensor| x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
                assert_eq!(values(rotated)?, values(expected)?, "dtype {dtype:?}");
            }
        }
        Ok(())
    }
}
