//! Reductions over everything or along one axis. `max`, `min` and `argmax`
//! return plain numbers, since they are selections with no gradient.

use crate::autograd::ops::reduce::{
    CumProdBackward, CumSumBackward, MeanBackward, ProdAxisBackward, ProdBackward, StdAxisBackward,
    StdBackward, SumAxisBackward, SumBackward,
};
use crate::cuda::kernels;
use crate::tensor::Tensor;
use crate::tensor::shape;
use crate::tensor::storage::Storage;

impl Tensor {
    /// Sum of every element, as a `[1]` tensor.
    pub fn sum(&self) -> Tensor {
        let out = match self.storage() {
            Storage::Cpu(data) => Tensor::scalar(data.iter().sum()),
            Storage::Cuda(buf) => {
                let out = kernels::sum(buf, self.numel()).expect("cuda sum");
                Tensor::raw(Storage::Cuda(out), vec![1], self.device())
            }
        };
        let shape = self.shape().to_vec();
        out.with_grad(&[self], || SumBackward { shape })
    }

    /// Mean of every element, as a `[1]` tensor.
    pub fn mean(&self) -> Tensor {
        let out = match self.storage() {
            Storage::Cpu(data) => Tensor::scalar(data.iter().sum::<f32>() / data.len() as f32),
            Storage::Cuda(buf) => {
                let out = kernels::mean(buf, self.numel()).expect("cuda mean");
                Tensor::raw(Storage::Cuda(out), vec![1], self.device())
            }
        };
        let (shape, count) = (self.shape().to_vec(), self.numel());
        out.with_grad(&[self], || MeanBackward { shape, count })
    }

    /// Sum along `axis`, dropping it from the shape.
    pub fn sum_axis(&self, axis: usize) -> Tensor {
        let (outer, size, inner) = shape::split_at_axis(self.shape(), axis);

        let mut out_shape = self.shape().to_vec();
        out_shape.remove(axis);

        let out = match self.storage() {
            Storage::Cuda(buf) => {
                let out = kernels::sum_axis(buf, self.shape(), axis).expect("cuda sum_axis");
                Tensor::raw(Storage::Cuda(out), out_shape.clone(), self.device())
            }
            Storage::Cpu(data) => {
                let mut acc = vec![0.0f32; outer * inner];
                for o in 0..outer {
                    for a in 0..size {
                        for i in 0..inner {
                            acc[o * inner + i] += data[(o * size + a) * inner + i];
                        }
                    }
                }
                Tensor::from_vec(acc, &out_shape)
            }
        };

        let shape = self.shape().to_vec();
        out.with_grad(&[self], || SumAxisBackward { shape, axis })
    }

    /// Sum along `axis`, keeping it as a dimension of size 1.
    pub fn sum_axis_keep(&self, axis: usize) -> Tensor {
        self.sum_axis(axis).unsqueeze(axis)
    }

    /// Mean along `axis`, dropping it from the shape.
    pub fn mean_axis(&self, axis: usize) -> Tensor {
        let size = self.dim(axis) as f32;
        self.sum_axis(axis).div_scalar(size)
    }

    /// Mean along `axis`, keeping it as a dimension of size 1.
    pub fn mean_axis_keep(&self, axis: usize) -> Tensor {
        self.mean_axis(axis).unsqueeze(axis)
    }

    /// Product of every element, as a `[1]` tensor.
    pub fn prod(&self) -> Tensor {
        let out = match self.storage() {
            Storage::Cpu(data) => Tensor::scalar(data.iter().product()),
            Storage::Cuda(_) => unimplemented!("cuda prod"),
        };
        let shape = self.shape().to_vec();
        let saved = out.clone();
        out.with_grad(&[self], move || ProdBackward {
            shape,
            input: self.detach(),
            output: saved,
        })
    }

    /// Product along `axis`, dropping it from the shape.
    pub fn prod_axis(&self, axis: usize) -> Tensor {
        let (outer, size, inner) = shape::split_at_axis(self.shape(), axis);
        let mut out_shape = self.shape().to_vec();
        out_shape.remove(axis);

        let out = match self.storage() {
            Storage::Cpu(data) => {
                let mut acc = vec![1.0f32; outer * inner];
                for o in 0..outer {
                    for i in 0..inner {
                        let mut p = 1.0f32;
                        for a in 0..size {
                            p *= data[(o * size + a) * inner + i];
                        }
                        acc[o * inner + i] = p;
                    }
                }
                Tensor::from_vec(acc, &out_shape)
            }
            Storage::Cuda(_) => unimplemented!("cuda prod_axis"),
        };

        let shape = self.shape().to_vec();
        let saved_out = out.clone();
        let saved_input = self.detach();
        out.with_grad(&[self], move || ProdAxisBackward {
            shape,
            axis,
            input: saved_input,
            output: saved_out,
        })
    }

    /// Standard deviation of every element, as a `[1]` tensor.
    pub fn std(&self) -> Tensor {
        assert!(self.numel() > 0, "std() of an empty tensor");
        let data = self.to_vec();
        let n = data.len() as f32;
        let mean = data.iter().sum::<f32>() / n;
        let var = data.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / n;
        let out = Tensor::scalar(var.sqrt());
        let (shape, count) = (self.shape().to_vec(), self.numel());
        let saved_input = self.detach();
        let saved_out = out.clone();
        out.with_grad(&[self], move || StdBackward {
            shape,
            count,
            input: saved_input,
            output: saved_out,
        })
    }

    /// Standard deviation along `axis`, dropping it from the shape.
    pub fn std_axis(&self, axis: usize) -> Tensor {
        let (outer, size, inner) = shape::split_at_axis(self.shape(), axis);
        let mut out_shape = self.shape().to_vec();
        out_shape.remove(axis);

        let data = self.to_vec();
        let mut mean = vec![0.0f32; outer * inner];
        let mut var = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut sum = 0.0f32;
                for a in 0..size {
                    sum += data[(o * size + a) * inner + i];
                }
                let m = sum / size as f32;
                mean[o * inner + i] = m;
                let mut v = 0.0f32;
                for a in 0..size {
                    let d = data[(o * size + a) * inner + i] - m;
                    v += d * d;
                }
                var[o * inner + i] = v / size as f32;
            }
        }
        let out_data: Vec<f32> = var.iter().map(|&v| v.sqrt()).collect();
        let out = Tensor::from_vec(out_data, &out_shape);

        let shape = self.shape().to_vec();
        let saved_input = self.detach();
        let saved_out = out.clone();
        let saved_mean = Tensor::from_vec(mean, &out_shape);
        out.with_grad(&[self], move || StdAxisBackward {
            shape,
            axis,
            input: saved_input,
            output: saved_out,
            mean: saved_mean,
        })
    }

    /// Cumulative sum along `axis`, same shape.
    pub fn cumsum(&self, axis: usize) -> Tensor {
        let (outer, size, inner) = shape::split_at_axis(self.shape(), axis);
        let data = self.to_vec();
        let mut out = vec![0.0f32; outer * size * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0f32;
                for a in 0..size {
                    let idx = (o * size + a) * inner + i;
                    acc += data[idx];
                    out[idx] = acc;
                }
            }
        }
        let shape = self.shape().to_vec();
        Tensor::from_vec(out, &shape).with_grad(&[self], || CumSumBackward { shape, axis })
    }

    /// Cumulative product along `axis`, same shape.
    pub fn cumprod(&self, axis: usize) -> Tensor {
        let (outer, size, inner) = shape::split_at_axis(self.shape(), axis);
        let data = self.to_vec();
        let mut out = vec![0.0f32; outer * size * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 1.0f32;
                for a in 0..size {
                    let idx = (o * size + a) * inner + i;
                    acc *= data[idx];
                    out[idx] = acc;
                }
            }
        }
        let shape = self.shape().to_vec();
        let saved_input = self.detach();
        let saved_out = Tensor::from_vec(out.clone(), &shape);
        Tensor::from_vec(out, &shape).with_grad(&[self], move || CumProdBackward {
            shape,
            axis,
            input: saved_input,
            output: saved_out,
        })
    }

    /// Largest element.
    pub fn max(&self) -> f32 {
        match self.storage() {
            Storage::Cpu(data) => data.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            Storage::Cuda(buf) => single(kernels::max(buf, self.numel()).expect("cuda max")),
        }
    }

    /// Smallest element.
    pub fn min(&self) -> f32 {
        match self.storage() {
            Storage::Cpu(data) => data.iter().copied().fold(f32::INFINITY, f32::min),
            Storage::Cuda(buf) => single(kernels::min(buf, self.numel()).expect("cuda min")),
        }
    }

    /// Population variance of every element.
    ///
    /// Panics if the tensor is empty.
    pub fn variance(&self) -> f32 {
        assert!(self.numel() > 0, "variance() of an empty tensor");
        let data = self.to_vec();
        let mean = data.iter().sum::<f32>() / data.len() as f32;
        data.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / data.len() as f32
    }

    /// Index of the largest element along `axis`, for each remaining position.
    ///
    /// For `[batch, classes]` and `axis = 1` this is the predicted class per row.
    pub fn argmax(&self, axis: usize) -> Vec<usize> {
        let (outer, size, inner) = shape::split_at_axis(self.shape(), axis);
        let data = self.to_vec();

        let mut out = vec![0usize; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut best = f32::NEG_INFINITY;
                for a in 0..size {
                    let value = data[(o * size + a) * inner + i];
                    if value > best {
                        best = value;
                        out[o * inner + i] = a;
                    }
                }
            }
        }
        out
    }
}

fn single(buf: crate::cuda::CudaBuffer) -> f32 {
    buf.to_vec().expect("cuda download")[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "variance() of an empty tensor")]
    fn variance_rejects_an_empty_vector() {
        let tensor = Tensor::from_vec(vec![], &[0]);
        assert_eq!(tensor.numel(), 0);
        tensor.variance();
    }

    #[test]
    #[should_panic(expected = "variance() of an empty tensor")]
    fn variance_rejects_a_zero_sized_dimension() {
        let tensor = Tensor::from_vec(vec![], &[2, 0]);
        assert_eq!(tensor.numel(), 0);
        tensor.variance();
    }

    #[test]
    fn variance_of_a_singleton_is_zero() {
        assert_eq!(Tensor::from_vec(vec![3.0], &[1]).variance(), 0.0);
    }

    #[test]
    fn variance_uses_the_population_denominator() {
        let tensor = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        assert_eq!(tensor.variance(), 1.25);
    }

    #[test]
    fn sum_axis_keep_on_1d_is_scalar_like() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]);
        let out = t.sum_axis_keep(0);
        assert_eq!(out.shape(), &[1]);
        assert_eq!(out.to_vec(), vec![6.0]);
    }

    #[test]
    fn mean_axis_keep_on_1d_is_scalar_like() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]);
        let out = t.mean_axis_keep(0);
        assert_eq!(out.shape(), &[1]);
        assert_eq!(out.to_vec(), vec![2.0]);
    }

    #[test]
    fn sum_axis_keep_on_2d_keeps_axis() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        assert_eq!(t.sum_axis_keep(0).shape(), &[1, 3]);
        assert_eq!(t.sum_axis_keep(0).to_vec(), vec![5.0, 7.0, 9.0]);
        assert_eq!(t.sum_axis_keep(1).shape(), &[2, 1]);
        assert_eq!(t.sum_axis_keep(1).to_vec(), vec![6.0, 15.0]);
    }

    #[test]
    fn mean_axis_keep_on_2d_keeps_axis() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        assert_eq!(t.mean_axis_keep(0).shape(), &[1, 3]);
        assert_eq!(t.mean_axis_keep(0).to_vec(), vec![2.5, 3.5, 4.5]);
        assert_eq!(t.mean_axis_keep(1).shape(), &[2, 1]);
        assert_eq!(t.mean_axis_keep(1).to_vec(), vec![2.0, 5.0]);
    }

    #[test]
    fn prod_of_all_elements() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        assert_eq!(t.prod().to_vec(), vec![24.0]);
    }

    #[test]
    fn prod_axis_drops_axis() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        assert_eq!(t.prod_axis(0).to_vec(), vec![4.0, 10.0, 18.0]);
        assert_eq!(t.prod_axis(1).to_vec(), vec![6.0, 120.0]);
    }

    #[test]
    fn std_of_all_elements() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        // mean = 2.5, var = 1.25, std = sqrt(1.25)
        let s = t.std().to_vec()[0];
        assert!((s - 1.25f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn std_axis_drops_axis() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        // axis 0: std of [1,4]=1.5, [2,5]=1.5, [3,6]=1.5
        let out = t.std_axis(0);
        assert_eq!(out.shape(), &[3]);
        for &v in &out.to_vec() {
            assert!((v - 1.5).abs() < 1e-6);
        }
        // axis 1: std of [1,2,3] ~0.816, [4,5,6] ~0.816
        let out = t.std_axis(1);
        assert_eq!(out.shape(), &[2]);
        for &v in &out.to_vec() {
            assert!((v - (2.0 / 3.0f32).sqrt()).abs() < 1e-6);
        }
    }

    #[test]
    fn cumsum_along_axis() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let out = t.cumsum(1);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.to_vec(), vec![1.0, 3.0, 6.0, 4.0, 9.0, 15.0]);
    }

    #[test]
    fn cumprod_along_axis() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let out = t.cumprod(1);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.to_vec(), vec![1.0, 2.0, 6.0, 4.0, 20.0, 120.0]);
    }

    #[test]
    #[should_panic(expected = "std() of an empty tensor")]
    fn std_rejects_empty() {
        let tensor = Tensor::from_vec(vec![], &[0]);
        assert_eq!(tensor.numel(), 0);
        tensor.std();
    }
}
