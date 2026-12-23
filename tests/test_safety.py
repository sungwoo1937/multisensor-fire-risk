"""AI 없이 동작하는 안전망을 확인한다."""

import pytest

from alarm import hold_alarm
import baseline
from baseline import FIRE_HOLD_S, HEAVY_SMOKE, RANGE_HOLD_S, STUCK_S, USUAL_CHANGE, rise_from_baseline
from features import make_windows
from guide import Guide
from safety import SILENT_S, SafetyNet
from simulator import make_run


@pytest.fixture(scope="module")
def fire_run():
    return make_run("live", "fire", zone="B", seed=20000)


def test_same_rule_alarm_as_file(fire_run, monkeypatch):
    monkeypatch.setattr(baseline, "ADAPT_S", float("inf"))  # 파일로 계산할 때는 기준선이 고정되어 있다
    net = SafetyNet()
    rise = rise_from_baseline(fire_run, ["temp", "smoke_raw", "flame"])
    burning = ((rise["smoke_raw"] >= 500) & ((rise["temp"] >= 5) | (rise["flame"] >= 1))) | (rise["smoke_raw"] >= HEAVY_SMOKE)
    expected = hold_alarm(fire_run, burning, FIRE_HOLD_S)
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
def test_unusual_same_as_file(situation, monkeypatch):
    monkeypatch.setattr(baseline, "ADAPT_S", float("inf"))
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


def make_rows(gas, seconds=300):
    """gas(t)만 다르고 나머지는 평소처럼 조금씩 흔들리는 노드."""
    return [{"node": "A1", "zone": "A", "ts": t, "temp": 24, "hum": 40, "smoke_raw": 600 + t % 5,
             "gas_raw": gas(t), "flame": 0} for t in range(seconds)]


@pytest.mark.parametrize("gas", [lambda t: 800 + t % 5 if t < 120 else 4095, lambda t: 800 + t % 5 if t < 120 else 802])
def test_broken_sensor_is_called_fault_not_gas_leak(gas):
    net = SafetyNet()
    for row in make_rows(gas):
        net.update(row, now=0)
        assert net.zone_alarm("A") == []
        if row["ts"] >= 120 + STUCK_S:
            assert net.zone_unusual("A") == {"gas_raw": "fault"}


def test_baseline_follows_slow_change_but_not_smoke():
    rule = baseline.LiveRule()
    for t in range(4 * 3600):
        rule.update({"ts": t, "temp": 24 + t / 3600 * 0.8, "hum": 40, "smoke_raw": 600 if t < 7200 else 800, "gas_raw": 800, "flame": 0})
    assert rule.baseline[0] > 26  # 네 시간 동안 3.2도 오른 방의 온도를 따라간다
    assert rule.baseline[2] == 600  # 갑자기 늘어난 연기는 평소로 여기지 않는다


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
