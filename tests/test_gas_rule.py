"""가스 규칙이 누출에는 울리고 알코올에는 울리지 않는지 확인한다."""

import numpy as np
import pytest

from baseline import GAS_HOLD_S, LiveRule
from building import make_building_run, make_events
from simulator import make_run


def gas_alarm_times(run, node="A1"):
    """가스 경보가 울린 시각들을 자극 시작 뒤 지난 초로 돌려준다."""
    rule = LiveRule()
    rows = run[run["node"] == node]
    start = run.loc[run["label"] != "normal", "ts"].min()
    times = []
    for row in rows.to_dict("records"):
        alarm = rule.update(row)
        if alarm and alarm["gas"]:
            times.append(row["ts"] - start)
    return times


@pytest.mark.parametrize("noise_scale", [1, 5])
def test_gas_leak_rings_and_alcohol_does_not(noise_scale):
    leak = make_run("live", "gas_leak", seed=1, noise_scale=noise_scale)
    times = gas_alarm_times(leak)
    assert times and GAS_HOLD_S <= times[0] < 300
    assert gas_alarm_times(make_run("live", "alcohol", seed=2, noise_scale=noise_scale)) == []


@pytest.mark.parametrize("situation, rings", [("gas_leak", True), ("alcohol", False), ("cooking_smoke", False)])
def test_gas_rule_in_building(situation, rings):
    for seed in (1, 2, 3):
        run, _ = make_building_run("test", make_events(situation, "A", np.random.default_rng(seed)), seed=seed)
        assert bool(gas_alarm_times(run)) == rings


def test_alarm_stays_on_while_gas_is_level():
    rows = [{"node": "A1", "zone": "A", "ts": t, "temp": 24, "hum": 40, "smoke_raw": 600,
             "gas_raw": 800 if t < 100 else 1500, "flame": 0} for t in range(400)]
    rule = LiveRule()
    alarms = [rule.update(row) for row in rows]
    first = next(t for t, alarm in enumerate(alarms) if alarm and alarm["gas"])
    assert first == 99 + GAS_HOLD_S
    assert all(alarm["gas"] for alarm in alarms[first:])
    assert not any(alarm["fire"] for alarm in alarms[60:])  # 가스 하나만으로 화재 경보는 울리지 않는다
