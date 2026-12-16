import numpy as np

import fastnn as fn


def test_tensor_from_vec_and_shape():
    t = fn.Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    assert t.shape() == [2, 2]
    assert t.ndim() == 2
    assert t.to_vec() == [1.0, 2.0, 3.0, 4.0]


def test_tensor_zeros_ones():
    z = fn.Tensor.zeros([2, 3])
    assert z.to_vec() == [0.0] * 6
    o = fn.Tensor.ones([2, 3])
    assert o.to_vec() == [1.0] * 6


def test_tensor_randn():
    t = fn.Tensor.randn([5, 5])
    assert t.shape() == [5, 5]


def test_tensor_from_numpy():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    t = fn.Tensor.from_numpy(arr)
    assert t.shape() == [2, 2]
    assert t.to_vec() == [1.0, 2.0, 3.0, 4.0]


def test_tensor_to_numpy():
    t = fn.Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    arr = t.to_numpy()
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (2, 2)
    assert arr.dtype == np.float32


def test_tensor_item():
    t = fn.Tensor([3.5], [1])
    assert t.item() == 3.5


def test_tensor_add_mul_matmul():
    a = fn.Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    b = fn.Tensor([1.0, 1.0, 1.0, 1.0], [2, 2])
    c = a.add(b)
    assert c.to_vec() == [2.0, 3.0, 4.0, 5.0]
    d = a.mul(b)
    assert d.to_vec() == [1.0, 2.0, 3.0, 4.0]


def test_tensor_relu():
    t = fn.Tensor([-1.0, 2.0, -3.0, 4.0], [4])
    r = t.relu()
    assert r.to_vec() == [0.0, 2.0, 0.0, 4.0]


def test_tensor_backward():
    t = fn.Tensor.randn([4, 8])
    w = fn.Tensor.randn([8, 3])
    logits = t.matmul(w)
    targets = [0, 1, 2, 0]
    loss = fn.cross_entropy(logits, targets)
    loss.backward()  # should not raise


def test_tensor_backward_populates_param_grads():
    fn.manual_seed(42)
    model = fn.Sequential()
    model.add(fn.Linear(8, 3))

    x = fn.Tensor.randn([4, 8])
    targets = [0, 1, 2, 0]
    logits = model.forward(x)
    loss = fn.cross_entropy(logits, targets)
    loss.backward()

    params = model.parameters()
    assert len(params) == 2
    for p in params:
        g = p.grad()
        assert g is not None, "gradient should be populated after backward"
        assert g.numel() > 0


def test_tensor_repr():
    t = fn.Tensor([1.0, 2.0], [2])
    s = repr(t)
    assert "Tensor" in s
    assert "[2]" in s
