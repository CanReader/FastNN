import os
import struct

import pytest

import fastnn as fn


def on_cuda(tensor):
    try:
        return tensor.to("cuda")
    except ValueError:
        pytest.skip("no CUDA device")


def test_save_training_and_load_training(tmp_path):
    path = str(tmp_path / "training.fdl")
    model = _make_model()
    optimizer = fn.Adam(model.parameters(), lr=0.001)
    x = fn.Tensor.randn([4, 4])
    targets = [0, 1, 2, 0]
    optimizer.zero_grad()
    fn.cross_entropy(model.forward(x), targets).backward()
    optimizer.step()

    fn.save_training_py(model, optimizer, 42, path)
    assert os.path.exists(path)

    model2 = _make_model()
    optimizer2 = fn.Adam(model2.parameters(), lr=0.001)
    step = fn.load_training_py(model2, optimizer2, path)
    assert step == 42

    for a, b in zip(model.parameters(), model2.parameters()):
        assert a.value().to_vec() == b.value().to_vec()

    # The next update must also match: this checks Adam's moments and bias-correction
    # step were restored, not merely the model weights.
    for current_model, current_optimizer in ((model, optimizer), (model2, optimizer2)):
        current_optimizer.zero_grad()
        fn.cross_entropy(current_model.forward(x), targets).backward()
        current_optimizer.step()
    for a, b in zip(model.parameters(), model2.parameters()):
        assert a.value().to_vec() == b.value().to_vec()


def test_load_training_missing_step_raises(tmp_path):
    path = str(tmp_path / "weights.fdl")
    model = _make_model()
    fn.save(model, path)

    model2 = _make_model()
    optimizer2 = fn.Adam(model2.parameters(), lr=0.001)
    with pytest.raises(RuntimeError):
        fn.load_training_py(model2, optimizer2, path)


def test_save_safetensors_and_load(tmp_path):
    path = str(tmp_path / "model.safetensors")
    model = _make_model()
    fn.save_safetensors_py(model, path)
    assert os.path.exists(path)

    model2 = _make_model()
    loaded, missing, unexpected = fn.load_safetensors_py(model2, path)
    assert len(missing) == 0, f"missing: {missing}"
    assert len(unexpected) == 0, f"unexpected: {unexpected}"
    assert len(loaded) > 0

    for a, b in zip(model.parameters(), model2.parameters()):
        assert a.value().to_vec() == b.value().to_vec()


def test_load_safetensors_renamed(tmp_path):
    path = str(tmp_path / "model.safetensors")
    model = _make_model()
    fn.save_safetensors_py(model, path)

    model2 = _make_model()
    loaded, missing, unexpected = fn.load_safetensors_renamed_py(model2, path, [])
    assert len(missing) == 0, f"missing: {missing}"
    assert len(unexpected) == 0, f"unexpected: {unexpected}"
    assert len(loaded) > 0


def test_save_safetensors_file_is_binary_safetensors(tmp_path):
    path = str(tmp_path / "model.safetensors")
    model = _make_model()
    fn.save_safetensors_py(model, path)

    with open(path, "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = f.read(header_len)
    assert b'"dtype":"F32"' in header


def test_dataloader_shuffle_uses_manual_seed_and_keeps_pairs_aligned():
    inputs = fn.Tensor(
        [value for i in range(12) for value in (float(i), float(i + 100))],
        [12, 2],
    )
    targets = fn.Tensor([float(i) for i in range(12)], [12, 1])
    loader = fn.DataLoader(inputs, targets, batch_size=3)
    loader.shuffle(True)

    fn.manual_seed(1234)
    first = list(loader.iter())
    first_inputs = [value for x, _ in first for value in x.to_vec()]
    first_targets = [value for _, y in first for value in y.to_vec()]

    fn.manual_seed(1234)
    second = list(loader.iter())
    second_inputs = [value for x, _ in second for value in x.to_vec()]
    second_targets = [value for _, y in second for value in y.to_vec()]

    assert first_inputs == second_inputs
    assert first_targets == second_targets
    assert first_targets != list(map(float, range(12)))
    assert first_targets == [value - 100.0 for value in first_inputs[1::2]]


def test_load_safetensors_renamed_uses_file_key_then_model_key(tmp_path):
    path = str(tmp_path / "renamed.safetensors")
    source = fn.Sequential()
    source.add(fn.Linear(4, 3))
    fn.save_safetensors_py(source, path)

    target = fn.Sequential()
    target.add(fn.ReLU())
    target.add(fn.Linear(4, 3))

    loaded, missing, unexpected = fn.load_safetensors_renamed_py(
        target,
        path,
        [("0.weight", "1.weight"), ("0.bias", "1.bias")],
    )
    assert set(loaded) == {"1.weight", "1.bias"}
    assert missing == []
    assert unexpected == []
    for source_param, target_param in zip(source.parameters(), target.parameters()):
        assert source_param.value().to_vec() == target_param.value().to_vec()


def test_loaders_preserve_model_device(tmp_path):
    on_cuda(fn.Tensor.zeros([1]))

    path = str(tmp_path / "model.fdl")
    source = _make_model()
    fn.save(source, path)

    target = _make_model()
    target.to("cuda")
    fn.load(target, path)
    assert all(param.value().is_cuda() for param in target.parameters())

    safe_path = str(tmp_path / "model.safetensors")
    fn.save_safetensors_py(source, safe_path)
    target_safe = _make_model()
    target_safe.to("cuda")
    loaded, missing, unexpected = fn.load_safetensors_py(target_safe, safe_path)
    assert loaded
    assert missing == []
    assert unexpected == []
    assert all(param.value().is_cuda() for param in target_safe.parameters())


def test_fdl_roundtrip_preserves_batchnorm_running_buffers(tmp_path):
    path = str(tmp_path / "batchnorm.fdl")
    model = fn.Sequential()
    batchnorm = fn.BatchNorm2d(1)
    model.add(batchnorm)
    x = fn.Tensor([1.0, 3.0, 5.0, 7.0], [4, 1, 1, 1])
    batchnorm.forward(x)

    expected = batchnorm.named_buffers()
    fn.save(model, path)

    restored_bn = fn.BatchNorm2d(1)
    restored = fn.Sequential()
    restored.add(restored_bn)
    fn.load(restored, path)

    for (name_a, value_a), (name_b, value_b) in zip(expected, restored_bn.named_buffers()):
        assert name_a == name_b
        assert value_a.to_vec() == value_b.to_vec()

    safe_path = str(tmp_path / "batchnorm.safetensors")
    fn.save_safetensors_py(model, safe_path)
    restored_safe_bn = fn.BatchNorm2d(1)
    restored_safe = fn.Sequential()
    restored_safe.add(restored_safe_bn)
    loaded, missing, unexpected = fn.load_safetensors_py(restored_safe, safe_path)
    assert missing == []
    assert unexpected == []
    assert len(loaded) == 4  # gamma, beta, running_mean, running_var
    for (_, expected_value), (_, restored_value) in zip(expected, restored_safe_bn.named_buffers()):
        assert expected_value.to_vec() == restored_value.to_vec()


def _write_legacy_fdl(path, params):
    with open(path, "wb") as checkpoint:
        checkpoint.write(struct.pack("<III", 0x46444C00, 1, len(params)))
        for index, param in enumerate(params):
            name = str(index).encode("utf-8")
            shape = param.shape()
            values = param.value().to_vec()
            checkpoint.write(struct.pack("<I", len(name)))
            checkpoint.write(name)
            checkpoint.write(struct.pack("<I", len(shape)))
            checkpoint.write(struct.pack("<" + "I" * len(shape), *shape))
            checkpoint.write(struct.pack("<" + "f" * len(values), *values))


def test_load_accepts_legacy_numeric_fdl_parameter_keys(tmp_path):
    path = str(tmp_path / "legacy.fdl")
    source = _make_model()
    _write_legacy_fdl(path, source.parameters())

    target = _make_model()
    fn.load(target, path)
    for source_param, target_param in zip(source.parameters(), target.parameters()):
        assert source_param.value().to_vec() == target_param.value().to_vec()


def test_load_rejects_missing_model_parameter_key(tmp_path):
    path = str(tmp_path / "incomplete.fdl")
    source = _make_model()
    _write_legacy_fdl(path, source.parameters()[:-1])

    target = _make_model()
    with pytest.raises(RuntimeError, match="no parameter"):
        fn.load(target, path)


def test_load_training_rejects_different_optimizer_type(tmp_path):
    path = str(tmp_path / "adam.fdl")
    model = _make_model()
    adam = fn.Adam(model.parameters(), lr=0.001)
    fn.save_training_py(model, adam, 3, path)

    other_model = _make_model()
    sgd = fn.SGD(other_model.parameters(), 0.1, 0.0, 0.0, 0.0, False)
    with pytest.raises(RuntimeError, match="optimizer does not match"):
        fn.load_training_py(other_model, sgd, path)


def test_training_checkpoint_preserves_large_u64_step(tmp_path):
    path = str(tmp_path / "large-step.fdl")
    model = _make_model()
    optimizer = fn.Adam(model.parameters(), lr=0.001)
    expected_step = 16_777_217  # first integer not exactly representable by F32

    fn.save_training_py(model, optimizer, expected_step, path)

    restored_model = _make_model()
    restored_optimizer = fn.Adam(restored_model.parameters(), lr=0.001)
    assert fn.load_training_py(restored_model, restored_optimizer, path) == expected_step


def test_dataset_and_loader_reject_scalar_tensors():
    scalar = fn.Tensor([1.0], [])
    rows = fn.Tensor([1.0, 2.0], [2])
    with pytest.raises(ValueError, match="batch dimension"):
        fn.TensorDataset(scalar, rows)
    with pytest.raises(ValueError, match="batch dimension"):
        fn.DataLoader(scalar, rows, batch_size=1)


def test_fdl_load_shape_error_does_not_partially_mutate_model(tmp_path):
    path = str(tmp_path / "source.fdl")
    source = fn.Sequential()
    source.add(fn.Linear(4, 3))
    source.add(fn.Linear(3, 2))
    fn.save(source, path)

    target = fn.Sequential()
    target.add(fn.Linear(4, 3))
    target.add(fn.Linear(3, 5))
    before = [param.value().to_vec() for param in target.parameters()]

    with pytest.raises(RuntimeError, match="shape mismatch"):
        fn.load(target, path)

    after = [param.value().to_vec() for param in target.parameters()]
    assert after == before


def test_training_load_optimizer_mismatch_does_not_mutate_model(tmp_path):
    path = str(tmp_path / "adam.fdl")
    source = _make_model()
    fn.save_training_py(source, fn.Adam(source.parameters(), lr=0.001), 3, path)

    target = _make_model()
    before = [param.value().to_vec() for param in target.parameters()]
    optimizer = fn.SGD(target.parameters(), 0.1, 0.0, 0.0, 0.0, False)
    with pytest.raises(RuntimeError, match="optimizer does not match"):
        fn.load_training_py(target, optimizer, path)
    assert [param.value().to_vec() for param in target.parameters()] == before


def test_safetensors_load_shape_error_does_not_partially_mutate_model(tmp_path):
    path = str(tmp_path / "source.safetensors")
    source = fn.Sequential()
    source.add(fn.Linear(4, 3))
    source.add(fn.Linear(3, 2))
    fn.save_safetensors_py(source, path)

    target = fn.Sequential()
    target.add(fn.Linear(4, 3))
    target.add(fn.Linear(3, 5))
    before = [param.value().to_vec() for param in target.parameters()]

    with pytest.raises(RuntimeError, match="shape mismatch"):
        fn.load_safetensors_py(target, path)

    after = [param.value().to_vec() for param in target.parameters()]
    assert after == before


def test_tensor_dataset_get_drops_batch_dimension():
    dataset = fn.TensorDataset(
        fn.Tensor([float(i) for i in range(24)], [2, 3, 4]),
        fn.Tensor([0.0, 1.0], [2]),
    )
    x, y = dataset.get(1)
    assert x.shape() == [3, 4]
    assert x.to_vec() == list(map(float, range(12, 24)))
    assert y.shape() == [1]
    assert y.to_vec() == [1.0]
    assert dataset.input_shape() == [3, 4]
    assert dataset.target_shape() == [1]


def test_dataloader_iter_is_lazy_and_reiterable():
    inputs = fn.Tensor([float(i) for i in range(10)], [10, 1])
    targets = fn.Tensor([float(i) for i in range(10)], [10, 1])
    loader = fn.DataLoader(inputs, targets, batch_size=4)

    epoch = loader.iter()
    assert not isinstance(epoch, list)
    first_x, first_y = next(epoch)
    assert first_x.shape() == [4, 1]
    assert first_y.to_vec() == [0.0, 1.0, 2.0, 3.0]
    remaining = list(epoch)
    assert [len(x.to_vec()) for x, _ in remaining] == [4, 2]
    assert next(iter(loader.iter()))[0].to_vec() == [0.0, 1.0, 2.0, 3.0]


def test_lookahead_exposes_inner_parameters_and_roundtrips_checkpoint(tmp_path):
    path = str(tmp_path / "lookahead.fdl")
    model = _make_model()
    optimizer = fn.Lookahead(fn.Adam(model.parameters(), lr=0.001), k=3, alpha=0.5)
    x = fn.Tensor.randn([4, 4])
    targets = [0, 1, 2, 0]

    assert len(optimizer.parameters()) == len(model.parameters())
    for _ in range(2):
        optimizer.zero_grad()
        fn.cross_entropy(model.forward(x), targets).backward()
        optimizer.step()

    fn.save_training_py(model, optimizer, 17, path)

    restored_model = _make_model()
    restored_optimizer = fn.Lookahead(
        fn.Adam(restored_model.parameters(), lr=0.001), k=3, alpha=0.5
    )
    assert fn.load_training_py(restored_model, restored_optimizer, path) == 17

    for original, restored in zip(model.parameters(), restored_model.parameters()):
        assert original.value().to_vec() == restored.value().to_vec()

    for current_model, current_optimizer in (
        (model, optimizer),
        (restored_model, restored_optimizer),
    ):
        current_optimizer.zero_grad()
        fn.cross_entropy(current_model.forward(x), targets).backward()
        current_optimizer.step()
    for original, restored in zip(model.parameters(), restored_model.parameters()):
        assert original.value().to_vec() == restored.value().to_vec()


def test_batch_exposes_tensors_and_validates_labels():
    inputs = fn.Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    targets = fn.Tensor([0.0, 1.0], [2, 1])
    batch = fn.Batch(inputs, targets)

    assert batch.inputs.shape() == [2, 2]
    assert batch.targets.shape() == [2, 1]
    assert batch.len() == 2
    assert batch.labels() == [0, 1]

    for invalid in (-1.0, 1.5, float("nan"), float("inf")):
        bad_batch = fn.Batch(inputs, fn.Tensor([invalid, 0.0], [2, 1]))
        with pytest.raises(ValueError, match="batch label"):
            bad_batch.labels()


def test_batch_rejects_incompatible_batch_dimensions():
    inputs = fn.Tensor([1.0, 2.0], [2, 1])
    targets = fn.Tensor([0.0, 1.0, 2.0], [3, 1])
    with pytest.raises(ValueError, match="Batch:"):
        fn.Batch(inputs, targets)


def test_load_training_rejects_optimizer_state_shape_mismatch(tmp_path):
    path = str(tmp_path / "optimizer-shape-mismatch.fdl")
    source = _make_model()
    source_optimizer = fn.Adam(source.parameters(), lr=0.001)
    x = fn.Tensor.randn([4, 4])
    targets = [0, 1, 2, 0]
    source_optimizer.zero_grad()
    fn.cross_entropy(source.forward(x), targets).backward()
    source_optimizer.step()
    fn.save_training_py(source, source_optimizer, 5, path)

    target = _make_model()
    before = [param.value().to_vec() for param in target.parameters()]

    incompatible = fn.Sequential()
    incompatible.add(fn.Linear(5, 8))
    incompatible.add(fn.ReLU())
    incompatible.add(fn.Linear(8, 3))
    optimizer = fn.Adam(incompatible.parameters(), lr=0.001)

    with pytest.raises(RuntimeError, match=r"optimizer state .* shape mismatch"):
        fn.load_training_py(target, optimizer, path)

    assert [param.value().to_vec() for param in target.parameters()] == before


def test_training_checkpoint_restores_optimizer_learning_rate(tmp_path):
    path = str(tmp_path / "optimizer-lr.fdl")
    source = _make_model()
    optimizer = fn.Adam(source.parameters(), lr=0.001)
    optimizer.set_lr(0.025)
    fn.save_training_py(source, optimizer, 12, path)

    restored_model = _make_model()
    restored_optimizer = fn.Adam(restored_model.parameters(), lr=0.5)
    assert fn.load_training_py(restored_model, restored_optimizer, path) == 12
    assert restored_optimizer.lr() == pytest.approx(0.025)


def test_training_checkpoint_restores_lookahead_inner_learning_rate(tmp_path):
    path = str(tmp_path / "lookahead-lr.fdl")
    source = _make_model()
    optimizer = fn.Lookahead(fn.Adam(source.parameters(), lr=0.001), k=3, alpha=0.5)
    optimizer.set_lr(0.025)
    fn.save_training_py(source, optimizer, 12, path)

    restored_model = _make_model()
    restored_optimizer = fn.Lookahead(fn.Adam(restored_model.parameters(), lr=0.5), k=3, alpha=0.5)
    assert fn.load_training_py(restored_model, restored_optimizer, path) == 12
    assert restored_optimizer.lr() == pytest.approx(0.025)


def test_load_training_rejects_different_optimizer_hyperparameters(tmp_path):
    path = str(tmp_path / "optimizer-config.fdl")
    source = _make_model()
    source_optimizer = fn.AdamW(source.parameters(), 0.001, 0.8, 0.95, 1e-6, 0.03)
    fn.save_training_py(source, source_optimizer, 9, path)

    target = _make_model()
    before = [param.value().to_vec() for param in target.parameters()]
    incompatible_optimizer = fn.AdamW(target.parameters(), 0.5, 0.8, 0.95, 1e-6, 0.01)
    with pytest.raises(RuntimeError, match="hyperparameters do not match"):
        fn.load_training_py(target, incompatible_optimizer, path)

    assert [param.value().to_vec() for param in target.parameters()] == before


def test_empty_dataloader_iteration_is_safe():
    inputs = fn.Tensor([], [0, 2])
    targets = fn.Tensor([], [0, 1])
    loader = fn.DataLoader(inputs, targets, batch_size=4)
    assert list(loader.iter()) == []
