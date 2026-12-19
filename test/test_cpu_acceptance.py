"""Small, generated workloads exercise the public CPU API without downloads."""
import pickle
from importlib import resources

import numpy as np
import pytest

from tmu.models.classification.coalesced_classifier import TMCoalescedClassifier
from tmu.models.classification.vanilla_classifier import TMClassifier


@pytest.mark.parametrize("model_type", [TMClassifier, TMCoalescedClassifier])
@pytest.mark.parametrize("weighted", [False, True])
def test_cpu_learning_and_checkpoint(model_type, weighted):
    rng = np.random.RandomState(19)
    X = rng.randint(0, 2, size=(256, 8)).astype(np.uint32)
    y = X[:, 0].copy()
    model = model_type(32, T=15, s=3.0, platform="CPU", weighted_clauses=weighted, seed=7)
    for _ in range(12):
        model.fit(X[:192], y[:192])
    prediction, scores = model.predict(X[192:], return_class_sums=True)
    assert scores.shape == (64, 2)
    assert np.isfinite(scores).all()
    assert np.mean(prediction == y[192:]) >= 0.85
    restored = pickle.loads(pickle.dumps(model))
    restored_prediction, restored_scores = restored.predict(X[192:], return_class_sums=True)
    np.testing.assert_array_equal(restored_prediction, prediction)
    np.testing.assert_array_equal(restored_scores, scores)
    restored.fit(X[:16], y[:16])
    assert restored.predict(X[192:]).shape == (64,)


@pytest.mark.parametrize("patch_dim", [(2, 2), (2, 3)])
def test_cpu_convolution_checkpoint(patch_dim):
    rng = np.random.RandomState(20)
    X = rng.randint(0, 2, size=(32, 5, 7)).astype(np.uint32)
    y = X[:, 0, 0].copy()
    model = TMClassifier(16, T=10, s=3.0, platform="CPU", patch_dim=patch_dim, seed=7)
    for _ in range(2):
        model.fit(X, y)
    prediction, scores = model.predict(X, return_class_sums=True)
    assert prediction.shape == (32,)
    assert scores.shape == (32, 2)
    assert model.clause_banks[0].number_of_patches > 1
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), prediction)


def test_packaged_runtime_resources():
    package = resources.files("tmu")
    for name in ("logging_example.json", "clause_bank/cuda/tensor_core.cu",
                 "clause_bank/cuda/clause_feedback.cu", "clause_bank/cuda/tools.cu"):
        assert package.joinpath(name).read_bytes(), f"Missing package resource: {name}"
