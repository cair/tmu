"""Opt in with TMU_RUN_CUDA_TESTS=1; missing CUDA then fails the run."""
import gc
import os
import pickle

import numpy as np
import pytest

from tmu.models.classification.vanilla_classifier import TMClassifier

pytestmark = pytest.mark.skipif(
    os.environ.get("TMU_RUN_CUDA_TESTS") != "1", reason="CUDA tests require explicit opt-in"
)


@pytest.fixture(autouse=True)
def caller_context():
    import pycuda.driver as cuda

    cuda.init()
    assert cuda.Device.count() > 0, "CUDA tests requested but no device is visible"
    context = cuda.Device(0).make_context()
    try:
        yield
    finally:
        # Unwind leaked pushes on a failing regression, then release our context.
        while cuda.Context.get_current() is not None:
            current = cuda.Context.get_current()
            cuda.Context.pop()
            if current == context:
                break
        context.detach()


def test_standard_cuda_uses_a_real_device_and_round_trips():
    import pycuda.driver as cuda

    caller_context = cuda.Context.get_current()
    rng = np.random.RandomState(43)
    X = rng.randint(0, 2, size=(24, 8)).astype(np.uint32)
    y = X[:, 0].copy()
    model = TMClassifier(8, T=10, s=3.0, platform="CUDA", weighted_clauses=True, seed=7)
    model.fit(X, y)
    assert cuda.Context.get_current() == caller_context
    assert all(model.clause_banks[c].device is not None for c in range(2))
    prediction, scores = model.predict(X, return_class_sums=True)
    restored = pickle.loads(pickle.dumps(model))
    assert all(restored.clause_banks[c].device is not None for c in range(2))
    restored_prediction, restored_scores = restored.predict(X, return_class_sums=True)
    np.testing.assert_array_equal(restored_prediction, prediction)
    np.testing.assert_array_equal(restored_scores, scores)
    del restored, model
    gc.collect()
    assert cuda.Context.get_current() == caller_context


def test_cuda_encoding_error_preserves_context(monkeypatch):
    import pycuda.driver as cuda
    import tmu.tools

    caller_context = cuda.Context.get_current()
    X = np.zeros((4, 8), dtype=np.uint32)
    y = np.array([0, 1, 0, 1], dtype=np.uint32)
    model = TMClassifier(8, T=10, s=3.0, platform="CUDA", seed=7)
    model.init(X, y)

    def failed_encoding(*args, **kwargs):
        raise ValueError("encoding failed")

    monkeypatch.setattr(tmu.tools, "encode", failed_encoding)
    with pytest.raises(ValueError, match="encoding failed"):
        model.clause_banks[0].prepare_X(X)
    assert cuda.Context.get_current() == caller_context
    del model
    gc.collect()
    assert cuda.Context.get_current() == caller_context
