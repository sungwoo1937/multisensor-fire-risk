"""윈도우와 특징이 의도대로 계산되는지 확인한다."""

import numpy as np
import pytest

from features import FEATURES, SENSORS, WINDOW_S, make_windows, window_features
from simulator import make_run


def features_of(smoke, ts=None):
    """연기만 smoke로 변하고 나머지는 0인 윈도우의 특징을 구한다."""
    smoke = np.asarray(smoke, dtype=float)
    ts = np.arange(len(smoke), dtype=float) if ts is None else ts
    rise = np.zeros((len(smoke), len(SENSORS)))
    rise[:, SENSORS.index("smoke_raw")] = smoke
    return window_features(ts, rise, np.zeros(len(smoke)))


def test_flat_window():
    f = features_of([10] * 30)
    assert list(f) == FEATURES
    assert f["smoke_raw_mean"] == 10
    assert f["smoke_raw_slope"] == 0
    assert f["smoke_raw_std"] == 0
    assert f["rising_count"] == 0


def test_rising_window():
    f = features_of(np.arange(30) * 5)  # 1초에 5씩 오른다
    assert f["smoke_raw_slope"] == pytest.approx(5)
    assert f["smoke_raw_max"] == 145
    assert f["rising_count"] == 1


def test_slope_is_right_when_rows_are_missing():
    ts = np.array([0.0, 1, 2, 5, 6, 20, 29])
    assert features_of(ts * 5, ts)["smoke_raw_slope"] == pytest.approx(5)


def test_window_does_not_see_future_or_old_values():
    run = make_run("fire_001", "fire", seed=1, missing_rate=0)
    windows = make_windows(run)
    end = run["ts"].min() + 200
    before = windows[(windows["node"] == "A1") & (windows["ts"] == end)]

    # 윈도우 밖(200초 뒤와, 기준선을 잰 뒤부터 170초까지)의 값을 바꿔도 특징은 그대로다.
    t = run["ts"] - run["ts"].min()
    run.loc[(t > 200) | ((t >= 60) & (t <= 200 - WINDOW_S)), "smoke_raw"] = 4000
    windows = make_windows(run)
    after = windows[(windows["node"] == "A1") & (windows["ts"] == end)]
    assert before[FEATURES].equals(after[FEATURES])


def test_label_is_last_second_and_recovery_is_marked():
    run = make_run("fire_001", "fire", seed=1, missing_rate=0)
    windows = make_windows(run)
    a = windows[windows["node"] == "A1"].set_index(windows["ts"][windows["node"] == "A1"] - run["ts"].min())
    # 화재는 120~359초, 회복은 360초부터다.
    assert a.loc[119, "label"] == "normal" and not a.loc[119, "recovery"]
    assert a.loc[120, "label"] == "fire"
    assert a.loc[359, "label"] == "fire" and not a.loc[359, "recovery"]
    assert a.loc[360, "label"] == "normal" and a.loc[360, "recovery"]
    # 불이 나지 않은 구역에는 회복 구간이 없다.
    assert not windows[windows["node"] != "A1"]["recovery"].any()


def test_fire_raises_three_sensors_together():
    for situation, count in [("fire", 3), ("alcohol", 1), ("normal", 0)]:
        run = make_run(f"{situation}_001", situation, seed=1, missing_rate=0)
        windows = make_windows(run)
        a = windows[windows["node"] == "A1"]
        assert a["rising_count"].max() == count


def test_step_only_picks_fewer_windows():
    run = make_run("fire_001", "fire", seed=1)
    every = make_windows(run)
    some = make_windows(run, step=5)
    kept = every[(every["ts"] - run["ts"].min()) % 5 == 0].reset_index(drop=True)
    assert some.equals(kept)


def test_recovering_sensor_does_not_look_like_gas_leak():
    # 고장 나서 700 낮아진 가스 값이 30초 동안 300 낮은 값까지 돌아오는 중
    ts = np.arange(WINDOW_S)
    rise = np.zeros((WINDOW_S, len(SENSORS)))
    rise[:, SENSORS.index("gas_raw")] = np.linspace(-700, -300, WINDOW_S)
    flame = np.zeros(WINDOW_S)
    assert window_features(ts, rise, flame)["gas_raw_slope"] == 0
    assert window_features(ts, rise, flame, cut_low=False)["gas_raw_slope"] > 10  # 자르지 않으면 급히 오르는 것으로 보인다
