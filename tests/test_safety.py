"""AI 없이 동작하는 안전망을 확인한다."""

import pytest

from baseline import THRESHOLDS, fire_alarm
from safety import SILENT_S, SafetyNet
from simulator import make_run


@pytest.fixture(scope="module")
def fire_run():
    return make_run("live", "fire", zone="B", seed=20000)


def test_same_rule_alarm_as_file(fire_run):
    net = SafetyNet()
    expected = fire_alarm(fire_run, THRESHOLDS, min_sensors=2)
    for row, alarm in zip(fire_run.to_dict("records"), expected):
        net.update(row, now=0)
        assert net.alarms.get(row["node"], {"fire": False})["fire"] == alarm
    assert expected.any()


def test_alarm_stays_on_when_sensor_is_cut(fire_run):
    net = SafetyNet()
    start = fire_run["ts"].min()
    for row in fire_run[fire_run["ts"] < start + 300].to_dict("records"):
        net.update(row, now=row["ts"])
    assert "fire" in net.zone_alarm("B")

    assert net.find_silent(now=start + 299 + SILENT_S - 1) == []
    assert "B1" in net.find_silent(now=start + 299 + SILENT_S)
    assert net.find_silent(now=start + 400) == []  # 같은 노드를 두 번 알리지 않는다
    assert "fire" in net.zone_alarm("B")  # 센서가 끊겨도 울리던 경보는 끄지 않는다


def test_reconnected_sensor_is_reported_once(fire_run):
    net = SafetyNet()
    rows = fire_run[fire_run["node"] == "B1"].to_dict("records")
    assert net.update(rows[0], now=0)[0]  # 처음 연결됨
    assert not net.update(rows[1], now=1)[0]
    assert net.find_silent(now=50) == ["B1"]
    assert net.update(rows[2], now=51)[0]  # 다시 연결됨
    assert net.find_silent(now=52) == []


def test_broken_value_is_rejected(fire_run):
    row = {**fire_run.iloc[0].to_dict(), "temp": float("nan")}
    with pytest.raises(ValueError):
        SafetyNet().update(row, now=0)
