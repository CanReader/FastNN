//! Tensor ops, one module per family. Each computes on the inputs' device and
//! attaches a rule from [`autograd::ops`](crate::autograd::ops).

pub mod activation;
pub mod arith;
pub mod conv;
pub mod index;
pub mod matmul;
pub mod norm;
pub mod pool;
pub mod reduce;
pub mod unary;
pub mod view;

use rayon::prelude::*;

use crate::cuda::{ffi, kernels};

use super::Tensor;
use super::shape;
use super::storage::Storage;

/// Rough per-element work of a CPU op, which decides how big a tensor has to be
/// before splitting it across rayon threads pays for the handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cost {
    /// A few instructions per element, limited by memory bandwidth: arithmetic,
    /// `neg`, `abs`, `sqrt`, `relu`, `clamp`.
    Cheap,
    /// A libm call or index arithmetic per element: `exp`, `ln`, `tanh`, `erf`,
    /// `powf`, broadcasting.
    Expensive,
}

impl Cost {
    /// Measured crossovers on 4 to 34 threads: cheap ops only win in parallel
    /// around 2^19 to 2^21 elements, expensive ones around 2^13 to 2^16.
    const fn parallel_threshold(self) -> usize {
        match self {
            Cost::Cheap => 1 << 20,
            Cost::Expensive => 1 << 15,
        }
    }
}

fn parallel(numel: usize, cost: Cost) -> bool {
    numel >= cost.parallel_threshold()
}

pub(crate) fn unary_op(
    x: &Tensor,
    cost: Cost,
    cpu: impl Fn(f32) -> f32 + Send + Sync,
    gpu: ffi::UnaryKernel,
) -> Tensor {
    match x.storage() {
        Storage::Cpu(data) => Tensor::from_vec(map(data, cost, cpu), x.shape()),
        Storage::Cuda(buf) => {
            let out = kernels::unary(buf, x.numel(), gpu).expect("cuda unary op");
            Tensor::raw(Storage::Cuda(out), x.shape().to_vec(), x.device())
        }
    }
}

pub(crate) fn scalar_op(
    x: &Tensor,
    s: f32,
    cost: Cost,
    cpu: impl Fn(f32, f32) -> f32 + Send + Sync,
    gpu: ffi::ScalarKernel,
) -> Tensor {
    match x.storage() {
        Storage::Cpu(data) => Tensor::from_vec(map(data, cost, |v| cpu(v, s)), x.shape()),
        Storage::Cuda(buf) => {
            let out = kernels::scalar(buf, s, x.numel(), gpu).expect("cuda scalar op");
            Tensor::raw(Storage::Cuda(out), x.shape().to_vec(), x.device())
        }
    }
}

pub(crate) fn binary_op(
    a: &Tensor,
    b: &Tensor,
    cpu: impl Fn(f32, f32) -> f32 + Send + Sync,
    gpu: ffi::BinaryKernel,
) -> Tensor {
    assert_eq!(
        a.device(),
        b.device(),
        "device mismatch: {} and {}; move one with .to()",
        a.device(),
        b.device()
    );

    if a.shape() != b.shape() {
        return broadcast_binary_op(a, b, cpu, gpu);
    }

    match (a.storage(), b.storage()) {
        (Storage::Cpu(x), Storage::Cpu(y)) => {
            Tensor::from_vec(zip(x, y, Cost::Cheap, cpu), a.shape())
        }
        (Storage::Cuda(x), Storage::Cuda(y)) => {
            let out = kernels::binary(x, y, a.numel(), gpu).expect("cuda binary op");
            Tensor::raw(Storage::Cuda(out), a.shape().to_vec(), a.device())
        }
        _ => unreachable!("devices already checked equal"),
    }
}

/// GPU expands both sides first, CPU walks broadcast strides and skips the copy.
fn broadcast_binary_op(
    a: &Tensor,
    b: &Tensor,
    cpu: impl Fn(f32, f32) -> f32 + Send + Sync,
    gpu: ffi::BinaryKernel,
) -> Tensor {
    let out_shape = shape::broadcast(a.shape(), b.shape());

    if a.is_cuda() {
        let a_full = view::broadcast_to(a, &out_shape);
        let b_full = view::broadcast_to(b, &out_shape);
        return binary_op(&a_full, &b_full, cpu, gpu);
    }

    let ndim = out_shape.len();
    let out_strides = shape::strides_for(&out_shape);
    let a_strides = shape::broadcast_strides(&shape::pad_left(a.shape(), ndim), &out_shape);
    let b_strides = shape::broadcast_strides(&shape::pad_left(b.shape(), ndim), &out_shape);

    let Some(a_data) = a.as_slice() else {
        unreachable!("broadcast_binary_op called on non-CPU tensor");
    };
    let Some(b_data) = b.as_slice() else {
        unreachable!("broadcast_binary_op called on non-CPU tensor");
    };

    let numel = shape::numel(&out_shape);
    let mut data = vec![0.0f32; numel];

    // The stride walk costs a div and a mod per dimension per element.
    if parallel(numel, Cost::Expensive) {
        data.par_iter_mut().enumerate().for_each(|(flat, out)| {
            let (mut rest, mut ai, mut bi) = (flat, 0usize, 0usize);
            for d in 0..ndim {
                let coord = rest / out_strides[d];
                rest %= out_strides[d];
                ai += coord * a_strides[d];
                bi += coord * b_strides[d];
            }
            *out = cpu(a_data[ai], b_data[bi]);
        });
    } else {
        for (flat, out) in data.iter_mut().enumerate() {
            let (mut rest, mut ai, mut bi) = (flat, 0usize, 0usize);
            for d in 0..ndim {
                let coord = rest / out_strides[d];
                rest %= out_strides[d];
                ai += coord * a_strides[d];
                bi += coord * b_strides[d];
            }
            *out = cpu(a_data[ai], b_data[bi]);
        }
    }

    Tensor::from_vec(data, &out_shape)
}

pub(crate) fn map(data: &[f32], cost: Cost, f: impl Fn(f32) -> f32 + Send + Sync) -> Vec<f32> {
    if parallel(data.len(), cost) {
        data.par_iter().map(|&v| f(v)).collect()
    } else {
        data.iter().map(|&v| f(v)).collect()
    }
}

pub(crate) fn zip(
    a: &[f32],
    b: &[f32],
    cost: Cost,
    f: impl Fn(f32, f32) -> f32 + Send + Sync,
) -> Vec<f32> {
    debug_assert_eq!(a.len(), b.len());
    if parallel(a.len(), cost) {
        a.par_iter()
            .zip(b.par_iter())
            .map(|(&x, &y)| f(x, y))
            .collect()
    } else {
        a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expensive_ops_go_parallel_sooner() {
        assert!(Cost::Expensive.parallel_threshold() < Cost::Cheap.parallel_threshold());
    }

    #[test]
    fn parallel_switches_at_the_threshold() {
        for cost in [Cost::Cheap, Cost::Expensive] {
            let t = cost.parallel_threshold();
            assert!(!parallel(t - 1, cost));
            assert!(parallel(t, cost));
        }
    }

    #[test]
    fn between_thresholds_only_expensive_goes_parallel() {
        let n = Cost::Expensive.parallel_threshold();
        assert!(parallel(n, Cost::Expensive));
        assert!(!parallel(n, Cost::Cheap));
    }

    // Both paths must give the same answer, whichever one the size picks.
    #[test]
    fn map_and_zip_match_serial_on_both_sides_of_the_threshold() {
        let f = |x: f32| (x * 0.5).exp();
        for n in [
            Cost::Expensive.parallel_threshold() - 1,
            Cost::Cheap.parallel_threshold(),
        ] {
            let a: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 0.01).collect();
            let b: Vec<f32> = (0..n).map(|i| (i % 31) as f32 * 0.1).collect();
            for cost in [Cost::Cheap, Cost::Expensive] {
                let mapped = map(&a, cost, f);
                assert!(mapped.iter().zip(&a).all(|(&m, &x)| m == f(x)));
                let zipped = zip(&a, &b, cost, |x, y| x * y + 1.0);
                assert!(
                    zipped
                        .iter()
                        .zip(a.iter().zip(&b))
                        .all(|(&z, (&x, &y))| z == x * y + 1.0)
                );
            }
        }
    }
}
