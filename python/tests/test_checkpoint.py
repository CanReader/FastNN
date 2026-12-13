import os

import pytest

import fastnn as fn


def test_save_and_load(tmp_path):
    path = str(tmp_path / "model.fdl")

    model = fn.Sequential()
    model.add(fn.Linear(8, 16))
    model.add(fn.ReLU())
    model.add(fn.Linear(16, 3))

    fn.save(model, path)
    assert os.path.exists(path)

    model2 = fn.Sequential()
    model2.add(fn.Linear(8, 16))
    model2.add(fn.ReLU())
    model2.add(fn.Linear(16, 3))
    fn.load(model2, path)

    # All parameters should match
    p1 = model.parameters()
    p2 = model2.parameters()
    assert len(p1) == len(p2)
    for a, b in zip(p1, p2):
        assert a.value().to_vec() == b.value().to_vec()

    os.remove(path)


def test_load_into_different_model_shape_fails(tmp_path):
    path = str(tmp_path / "model.fdl")

    model = fn.Sequential()
    model.add(fn.Linear(8, 16))
    model.add(fn.Linear(16, 3))
    fn.save(model, path)

    # Different architecture -> shapes won't match
    model2 = fn.Sequential()
    model2.add(fn.Linear(4, 8))
    model2.add(fn.Linear(8, 3))

    try:
        fn.load(model2, path)
        pytest.fail("Expected load to fail with shape mismatch")
    except Exception:
        pass  # expected

    os.remove(path)
