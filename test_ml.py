import pytest

from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)


def test_inference_predicts_both_classes():
    """Return the expected class for each of two distinct inputs."""
    X_train = [[0], [0], [10], [10]]
    y_train = [0, 0, 1, 1]
    model = train_model(X_train, y_train)

    predictions = inference(model, [[0], [10]])

    assert predictions.tolist() == [0, 1]


def test_saved_model_preserves_predictions(tmp_path):
    """A reloaded model gives the same predictions as the original."""
    model = train_model([[0], [0], [10], [10]], [0, 0, 1, 1])
    inputs = [[0], [10]]
    path = tmp_path / "model.pkl"

    save_model(model, path)
    reloaded_model = load_model(path)

    assert inference(reloaded_model, inputs).tolist() == (
        inference(model, inputs).tolist()
    )


def test_compute_model_metrics():
    """Check precision, recall, and F1 against hand-calculated values."""
    actual = [1, 1, 1, 0, 0, 0]
    predicted = [1, 0, 0, 1, 0, 0]

    precision, recall, f1 = compute_model_metrics(actual, predicted)

    assert precision == pytest.approx(1 / 2)
    assert recall == pytest.approx(1 / 3)
    assert f1 == pytest.approx(2 / 5)
