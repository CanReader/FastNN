import os

import pytest

import fastnn as fn


def _linear_model():
    model = fn.Sequential()
    model.add(fn.Linear(8, 16))
    model.add(fn.ReLU())
    model.add(fn.Linear(16, 3))
    return model


def test_save_and_load(tmp_path):
    path = str(tmp_path / "model.fdl")
    model = _linear_model()

    fn.save(model, path)
    assert os.path.exists(path)

    model2 = _linear_model()
    fn.load(model2, path)

    p1 = model.parameters()
    p2 = model2.parameters()
    assert len(p1) == len(p2)
    for a, b in zip(p1, p2):
        assert a.value().to_vec() == b.value().to_vec()

    os.remove(path)


def test_save_and_load_preserves_batchnorm_buffers_and_eval_output(tmp_path):
    path = str(tmp_path / "batchnorm.fdl")
    fn.manual_seed(7)

    model = fn.Sequential()
    model.add(fn.BatchNorm2d(2))
    model.train()
    model.forward(fn.Tensor([1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0], [2, 2, 1, 2]))

    model.eval()
    sample = fn.Tensor([2.0, 6.0, 4.0, 8.0], [1, 2, 1, 2])
    expected_output = model.forward(sample).to_vec()
    expected_buffers = [(name, value.to_vec()) for name, value in model.named_buffers()]

    fn.save(model, path)

    restored = fn.Sequential()
    restored.add(fn.BatchNorm2d(2))
    fn.load(restored, path)
    restored.eval()

    actual_buffers = [(name, value.to_vec()) for name, value in restored.named_buffers()]
    assert actual_buffers == expected_buffers
    assert restored.forward(sample).to_vec() == pytest.approx(expected_output, abs=1e-6)


def test_load_preserves_cuda_parameter_device_when_available(tmp_path):
    path = str(tmp_path / "cuda.fdl")
    source = _linear_model()
    try:
        source.to("cuda")
    except ValueError:
        pytest.skip("CUDA is not available")

    fn.save(source, path)

    restored = _linear_model()
    restored.to("cuda")
    fn.load(restored, path)
    assert all(param.value().device() == "cuda:0" for param in restored.parameters())


def test_load_rejects_missing_parameter_without_partial_mutation(tmp_path):
    path = str(tmp_path / "incomplete.fdl")
    source = fn.Sequential()
    source.add(fn.Linear(8, 16))
    fn.save(source, path)

    target = fn.Sequential()
    first = fn.Linear(8, 16)
    target.add(first)
    target.add(fn.Linear(16, 3))
    before = [p.value().to_vec() for p in target.parameters()]

    with pytest.raises(RuntimeError, match="missing tensor"):
        fn.load(target, path)

    after = [p.value().to_vec() for p in target.parameters()]
    assert after == before


def test_load_rejects_unexpected_tensor(tmp_path):
    path = str(tmp_path / "extra.fdl")
    source = _linear_model()
    fn.save(source, path)

    target = fn.Sequential()
    target.add(fn.Linear(8, 16))

    with pytest.raises(RuntimeError, match="unexpected tensor"):
        fn.load(target, path)


def test_load_into_different_model_shape_fails(tmp_path):
    path = str(tmp_path / "model.fdl")

    model = fn.Sequential()
    model.add(fn.Linear(8, 16))
    model.add(fn.Linear(16, 3))
    fn.save(model, path)

    model2 = fn.Sequential()
    model2.add(fn.Linear(4, 8))
    model2.add(fn.Linear(8, 3))

    with pytest.raises(RuntimeError, match="shape"):
        fn.load(model2, path)
