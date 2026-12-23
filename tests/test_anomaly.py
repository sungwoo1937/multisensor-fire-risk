"""배운 적 없는 상황과 이상 탐지의 기준 고르기를 확인한다."""

import numpy as np
import pandas as pd
import pytest

from anomaly import MEANS, choose_limit, event_result, train_detector
from features import make_windows
from simulator import RISE, UNSEEN_RISE, make_run


def test_unseen_situations_are_not_in_training_list():
    assert not set(UNSEEN_RISE) & set(RISE)


@pytest.mark.parametrize("situation", list(UNSEEN_RISE))
def test_unseen_run_changes_only_its_zone(situation):
    run = make_run("test", situation, zone="B", seed=1, missing_rate=0)
    assert (run[run["zone"] == "B"]["label"] == situation).sum() == 240
    assert (run[run["zone"] != "B"]["label"] == "normal").all()


def held_table(seconds):
    """회차 하나, 노드 하나의 매초 표."""
    return pd.DataFrame({"run_id": "x_001", "node": "A1", "ts": range(seconds), "label": "normal"})


def test_choose_limit_ignores_short_peaks():
    values = np.zeros(60)
    values[5:10] = 3  # 5초만 튄 것은 15초를 채우지 못한다
    values[20:50] = 2  # 30초 이어진다
    assert choose_limit(held_table(60), values, [1, 2, 3]) == 2


def test_event_result_counts_only_during_event():
    windows = held_table(100)
    windows.loc[50:, "label"] = "smolder"
    assert event_result(windows, np.arange(100) < 40) == "0/1"  # 사건 전에 울린 것은 세지 않는다
    assert event_result(windows, np.arange(100) >= 60) == "1/1 (24초)"


def test_detector_gives_fire_higher_score_than_normal():
    normal = make_windows(make_run("normal_001", "normal", seed=1), step=5)
    model = train_detector(normal, MEANS)
    windows = make_windows(make_run("fire_001", "fire", zone="A", seed=2), step=5)
    score = pd.Series(-model.score_samples(windows[MEANS]))
    peak = (windows["label"] == "fire") & (windows["ts"] >= windows["ts"].max() - 300)
    assert score[peak].min() > score[windows["zone"] != "A"].median()
