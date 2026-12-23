"""직접 구현한 1D-CNN의 계산이 맞는지 확인한다."""

import numpy as np
import pytest

from building import Event, make_building_run
from cnn import CHANNELS, Cnn, make_sequence, make_sequences
from features import WINDOW_S, make_windows


def test_gradients_match_small_changes():
    """가중치를 아주 조금 바꿔 본 결과와 역전파로 구한 기울기가 같아야 한다."""
    rng = np.random.default_rng(0)
    model = Cnn(["a", "b", "c"])
    model.weights = [w.astype(float) for w in model.weights]
    x, answer = rng.normal(size=(6, WINDOW_S, len(CHANNELS))), np.array([0, 1, 2, 0, 1, 2])
    _, gradients = model.gradients(x, answer)
    for weight, gradient in zip(model.weights, gradients):
        for _ in range(5):
            place = tuple(rng.integers(size) for size in weight.shape)
            old = weight[place]
            weight[place] = old + 1e-6
            more = model.gradients(x, answer)[0]
            weight[place] = old - 1e-6
            less = model.gradients(x, answer)[0]
            weight[place] = old
            assert gradient[place] == pytest.approx((more - less) / 2e-6, abs=1e-6)


def test_learns_rising_and_falling():
    rng = np.random.default_rng(0)
    ramp = np.linspace(0, 1, WINDOW_S)[:, None]
    x = rng.normal(0, 0.1, (400, WINDOW_S, len(CHANNELS))).astype(np.float32)
    x[:200] += ramp.astype(np.float32)
    x[200:] += ramp[::-1].astype(np.float32)
    labels = np.array(["up"] * 200 + ["down"] * 200)
    model = Cnn(["down", "up"]).fit(x[::2], labels[::2], steps=200)
    answer = model.classes_[model.predict_proba(x[1::2]).argmax(axis=1)]
    assert (answer == labels[1::2]).mean() > 0.95


def test_missing_seconds_use_previous_value():
    t = np.array([0.0, 1, 2, 5])
    values = np.zeros((4, len(CHANNELS)))
    values[:, 0] = [1, 2, 3, 4]
    sequence = make_sequence(t, values)
    assert sequence.shape == (WINDOW_S, len(CHANNELS))
    assert np.allclose(np.sinh(sequence[-6:, 0]) * 0.5, [1, 2, 3, 3, 3, 4])


def test_same_windows_as_random_forest():
    run, _ = make_building_run("test", [Event("fire", "B", 100, 100)], seconds=250, seed=1)
    _, labels = make_sequences(run, step=5)
    assert labels.tolist() == make_windows(run, step=5)["label"].tolist()
