"""임계값 규칙과 평가 함수가 의도대로 동작하는지 확인한다."""

import pandas as pd
import pytest

from baseline import THRESHOLDS, fire_alarm, rise_from_baseline
from evaluate import count_alarm_runs, detection_delays
from simulator import make_run


def make_table(smoke, label=None, node="A1"):
    """연기 값만 다르고 나머지는 일정한, 계산하기 쉬운 회차를 만든다."""
    n = len(smoke)
    return pd.DataFrame({
        "run_id": "fire_001", "node": node, "zone": node[0], "ts": range(n),
        "temp": 24.0, "hum": 40.0, "smoke_raw": smoke, "gas_raw": 800, "flame": 0,
        "label": label or ["normal"] * n, "situation": "fire",
    })


def test_rise_uses_each_node_baseline():
    a = make_table([600] * 60 + [900], node="A1")
    b = make_table([700] * 60 + [900], node="B1")
    rise = rise_from_baseline(pd.concat([a, b], ignore_index=True), ["smoke_raw"])
    assert rise["smoke_raw"].iloc[60] == 300  # A1: 900 - 600
    assert rise["smoke_raw"].iloc[121] == 200  # B1: 900 - 700


def test_alarm_starts_exactly_at_threshold():
    run = make_table([600] * 60 + [1099, 1100])
    alarm = fire_alarm(run, {"smoke_raw": 500})
    assert not alarm.iloc[60]
    assert alarm.iloc[61]


def test_min_sensors():
    run = make_table([600] * 60 + [1200])  # 연기만 기준을 넘는다
    assert fire_alarm(run, THRESHOLDS, min_sensors=1).iloc[60]
    assert not fire_alarm(run, THRESHOLDS, min_sensors=2).iloc[60]


def test_no_alarm_during_calibration():
    run = make_table([600] * 30 + [3000] * 30)
    assert not fire_alarm(run).any()


def test_delay_and_missed_fire():
    label = ["normal"] * 60 + ["fire"] * 20
    caught = make_table([600] * 70 + [1200] * 10, label)
    missed = make_table([600] * 80, label).assign(run_id="fire_002")
    data = pd.concat([caught, missed], ignore_index=True)
    delays = detection_delays(data, fire_alarm(data))
    assert delays["fire_001"] == 10
    assert pd.isna(delays["fire_002"])
    assert count_alarm_runs(data, fire_alarm(data))["fire"] == 1


@pytest.mark.parametrize("min_sensors", [1, 2])
def test_simulated_fire_and_normal(min_sensors):
    for seed in range(10):
        normal = make_run("normal_001", "normal", seed=seed)
        assert not fire_alarm(normal, min_sensors=min_sensors).any()

        fire = make_run("fire_001", "fire", zone="B", seed=seed)
        alarm = fire_alarm(fire, min_sensors=min_sensors)
        assert set(fire[alarm]["zone"]) == {"B"}  # 불이 난 구역에서만 울린다
