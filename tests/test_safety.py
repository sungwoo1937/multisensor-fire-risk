"""AI 없이 동작하는 안전망을 확인한다."""

import pytest

from alarm import hold_alarm
from baseline import RANGE_HOLD_S, THRESHOLDS, USUAL_CHANGE, fire_alarm
from features import make_windows
from guide import Guide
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


def feed(run):
    """회차를 모두 넣고 (노드, 시각)마다 평소와 다르다고 본 센서를 모은다."""
    net = SafetyNet()
    found = {}
    for row in run.to_dict("records"):
        net.update(row, now=0)
        found[row["node"], row["ts"]] = net.unusual[row["node"]]
    return found


@pytest.mark.parametrize("situation", ["cold_air", "sensor_fault"])
def test_unusual_same_as_file(situation):
    run = make_run("test", situation, zone="B", seed=20001)
    windows = make_windows(run, cut_low=False)
    over = (windows[[f"{name}_mean" for name in USUAL_CHANGE]].abs() > list(USUAL_CHANGE.values())).any(axis=1)
    held = hold_alarm(windows, over, RANGE_HOLD_S)
    found = feed(run)
    assert [bool(found[key]) for key in zip(windows["node"], windows["ts"])] == held.tolist()
    assert held.any()


def test_broken_gas_sensor_is_unusual_but_not_alarm():
    run = make_run("test", "sensor_fault", zone="B", seed=20002)
    net, seen, alarms = SafetyNet(), [], set()
    for row in run.to_dict("records"):
        net.update(row, now=0)
        seen.append(net.zone_unusual("B"))
        alarms.update(net.zone_alarm("B"))
        assert net.zone_unusual("A") == {}
    assert {"gas_raw": "low"} in seen
    assert not alarms


def test_long_normal_run_is_not_unusual():
    run = make_run("test", "normal", seed=20003, before=3600, stimulus=0, recovery=0)
    assert not any(feed(run).values())


def test_restarted_sensor_forgets_old_values():
    rows = make_run("test", "sensor_fault", zone="B", seed=20002)
    rows = rows[rows["node"] == "B1"].to_dict("records")
    net = SafetyNet()
    for row in rows[:330]:
        net.update(row, now=0)
    assert net.zone_unusual("B") == {"gas_raw": "low"}
    net.update(rows[0], now=0)
    assert net.zone_unusual("B") == {}


def test_unusual_does_not_change_route():
    guide = Guide()
    before = guide.update(0)
    guide.on_message("alarm/A", {"alarm": False, "kinds": [], "unusual": {"gas_raw": "low"}}, 1)
    assert guide.update(30) == before
