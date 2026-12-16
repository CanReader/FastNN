"""Shape mistakes must raise ValueError, not a Rust panic.

A panic reaches Python as PanicException, which is a BaseException, so
`except Exception` does not catch it.
"""

import operator

import pytest

import fastnn as fn

OPS = [
    fn.Tensor.add,
    fn.Tensor.mul,
    fn.Tensor.matmul,
    operator.add,
    operator.mul,
    operator.matmul,
]


def on_cuda(tensor):
    """`tensor` on the GPU. Skips the test on a build or machine without one."""
    try:
        return tensor.to("cuda")
    except ValueError:
        pytest.skip("no CUDA device")


@pytest.mark.parametrize("op", OPS)
def test_mismatched_shapes_raise_value_error(op):
    with pytest.raises(ValueError):
        op(fn.Tensor.zeros([2, 3]), fn.Tensor.zeros([4, 5]))


@pytest.mark.parametrize("op", OPS)
def test_mismatched_devices_raise_value_error(op):
    cpu = fn.Tensor.zeros([2, 2])
    gpu = on_cuda(cpu)
    with pytest.raises(ValueError):
        op(cpu, gpu)


def test_backward_on_a_non_scalar_raises_value_error():
    with pytest.raises(ValueError):
        fn.Tensor.zeros([2, 2]).backward()


@pytest.mark.parametrize(
    ("shape", "targets"),
    [
        ([6], [0]),  # logits must be [batch, classes]
        ([2, 3], [0]),  # one target per row
        ([2, 3], [0, 3]),  # target outside 0..classes
    ],
)
def test_cross_entropy_with_bad_input_raises_value_error(shape, targets):
    with pytest.raises(ValueError):
        fn.cross_entropy(fn.Tensor.zeros(shape), targets)


@pytest.mark.parametrize("shape", [[4, 5], []])
def test_linear_forward_with_wrong_input_raises_value_error(shape):
    with pytest.raises(ValueError):
        fn.Linear(8, 3).forward(fn.Tensor.zeros(shape))


def test_linear_forward_on_another_device_raises_value_error():
    x = on_cuda(fn.Tensor.zeros([4, 8]))
    with pytest.raises(ValueError):
        fn.Linear(8, 3).forward(x)


def test_set_value_with_a_different_shape_raises_value_error():
    weight = fn.Linear(8, 3).parameters()[0]
    with pytest.raises(ValueError):
        weight.set_value(fn.Tensor.zeros([3, 7]))
