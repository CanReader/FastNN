//! Derivatives of reductions, which broadcast the gradient back out.

use crate::autograd::Backward;
use crate::tensor::Tensor;
use crate::tensor::shape;

/// Every element gets the whole gradient.
pub struct SumBackward {
    pub shape: Vec<usize>,
}

impl Backward for SumBackward {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        vec![Tensor::full(&self.shape, grad.item()).to(grad.device())]
    }
    fn name(&self) -> &'static str {
        "Sum"
    }
}

/// Like sum, divided by the element count.
pub struct MeanBackward {
    pub shape: Vec<usize>,
    pub count: usize,
}

impl Backward for MeanBackward {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        let share = grad.item() / self.count as f32;
        vec![Tensor::full(&self.shape, share).to(grad.device())]
    }
    fn name(&self) -> &'static str {
        "Mean"
    }
}

/// Copy the gradient back along the collapsed axis.
pub struct SumAxisBackward {
    pub shape: Vec<usize>,
    pub axis: usize,
}

impl Backward for SumAxisBackward {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        let (outer, size, inner) = shape::split_at_axis(&self.shape, self.axis);
        let g = grad.to_vec();

        let mut out = vec![0.0f32; outer * size * inner];
        for o in 0..outer {
            for a in 0..size {
                let row = (o * size + a) * inner;
                out[row..row + inner].copy_from_slice(&g[o * inner..(o + 1) * inner]);
            }
        }
        vec![Tensor::from_vec(out, &self.shape).to(grad.device())]
    }
    fn name(&self) -> &'static str {
        "SumAxis"
    }
}

/// Gradient of `prod`: grad * prod / x. Skips zero inputs to avoid NaN.
pub struct ProdBackward {
    pub shape: Vec<usize>,
    pub input: Tensor,
    pub output: Tensor,
}

impl Backward for ProdBackward {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        let g = grad.item();
        let o = self.output.item();
        let x = self.input.detach().to_vec();
        let data: Vec<f32> = x
            .iter()
            .map(|&xi| if xi == 0.0 { 0.0 } else { g * o / xi })
            .collect();
        vec![Tensor::from_vec(data, &self.shape).to(grad.device())]
    }
    fn name(&self) -> &'static str {
        "Prod"
    }
}

/// Gradient of `prod_axis` along the collapsed axis.
pub struct ProdAxisBackward {
    pub shape: Vec<usize>,
    pub axis: usize,
    pub input: Tensor,
    pub output: Tensor,
}

impl Backward for ProdAxisBackward {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        let (outer, size, inner) = shape::split_at_axis(&self.shape, self.axis);
        let g = grad.to_vec();
        let x = self.input.to_vec();
        let out = self.output.to_vec();

        let mut data = vec![0.0f32; outer * size * inner];
        for o in 0..outer {
            for i in 0..inner {
                let pos = o * inner + i;
                let grad_val = g[pos];
                let out_val = out[pos];
                for a in 0..size {
                    let idx = (o * size + a) * inner + i;
                    let xi = x[idx];
                    data[idx] = if xi == 0.0 {
                        0.0
                    } else {
                        grad_val * out_val / xi
                    };
                }
            }
        }
        vec![Tensor::from_vec(data, &self.shape).to(grad.device())]
    }
    fn name(&self) -> &'static str {
        "ProdAxis"
    }
}

/// Gradient of `std`: grad * (x - mean) / (n * std).
pub struct StdBackward {
    pub shape: Vec<usize>,
    pub count: usize,
    pub input: Tensor,
    pub output: Tensor,
}

impl Backward for StdBackward {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        let g = grad.item();
        let s = self.output.item();
        let n = self.count as f32;
        let x = self.input.detach().to_vec();
        let mean = x.iter().sum::<f32>() / n;
        let data: Vec<f32> = x
            .iter()
            .map(|&xi| {
                if s == 0.0 {
                    0.0
                } else {
                    g * (xi - mean) / (n * s)
                }
            })
            .collect();
        vec![Tensor::from_vec(data, &self.shape).to(grad.device())]
    }
    fn name(&self) -> &'static str {
        "Std"
    }
}

/// Gradient of `std_axis` along the collapsed axis.
pub struct StdAxisBackward {
    pub shape: Vec<usize>,
    pub axis: usize,
    pub input: Tensor,
    pub output: Tensor,
    pub mean: Tensor,
}

impl Backward for StdAxisBackward {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        let (outer, size, inner) = shape::split_at_axis(&self.shape, self.axis);
        let g = grad.to_vec();
        let x = self.input.to_vec();
        let m = self.mean.to_vec();
        let s = self.output.to_vec();

        let mut data = vec![0.0f32; outer * size * inner];
        for o in 0..outer {
            for i in 0..inner {
                let pos = o * inner + i;
                let mean_val = m[pos];
                let std_val = s[pos];
                let grad_val = g[pos];
                if std_val == 0.0 {
                    continue;
                }
                for a in 0..size {
                    let idx = (o * size + a) * inner + i;
                    data[idx] = grad_val * (x[idx] - mean_val) / (size as f32 * std_val);
                }
            }
        }
        vec![Tensor::from_vec(data, &self.shape).to(grad.device())]
    }
    fn name(&self) -> &'static str {
        "StdAxis"
    }
}

/// Gradient of `cumsum`: reverse cumulative sum of the gradient along the axis.
pub struct CumSumBackward {
    pub shape: Vec<usize>,
    pub axis: usize,
}

impl Backward for CumSumBackward {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        let (outer, size, inner) = shape::split_at_axis(grad.shape(), self.axis);
        let g = grad.to_vec();
        let mut data = vec![0.0f32; outer * size * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0f32;
                for a in (0..size).rev() {
                    let idx = (o * size + a) * inner + i;
                    acc += g[idx];
                    data[idx] = acc;
                }
            }
        }
        vec![Tensor::from_vec(data, &self.shape).to(grad.device())]
    }
    fn name(&self) -> &'static str {
        "CumSum"
    }
}

/// Gradient of `cumprod`: sum of `grad * output / x` over future positions along the axis.
pub struct CumProdBackward {
    pub shape: Vec<usize>,
    pub axis: usize,
    pub input: Tensor,
    pub output: Tensor,
}

impl Backward for CumProdBackward {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        let (outer, size, inner) = shape::split_at_axis(&self.shape, self.axis);
        let g = grad.to_vec();
        let x = self.input.to_vec();
        let o = self.output.to_vec();
        let mut data = vec![0.0f32; outer * size * inner];
        for oo in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0f32;
                for a in (0..size).rev() {
                    let k_idx = (oo * size + a) * inner + i;
                    acc += g[k_idx] * o[k_idx];
                    let j_idx = (oo * size + a) * inner + i;
                    let xj = x[j_idx];
                    data[j_idx] = if xj != 0.0 { acc / xj } else { 0.0 };
                }
            }
        }
        vec![Tensor::from_vec(data, &self.shape).to(grad.device())]
    }
    fn name(&self) -> &'static str {
        "CumProd"
    }
}
