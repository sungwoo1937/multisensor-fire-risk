"""건물 시뮬레이터가 상식에 맞게 움직이는지 확인한다."""

import numpy as np
import pytest

import building
from evaluate_building import judge_alarms
from building import DOORS, GAS, HEAT, LIVE_SITUATIONS, SMOKE, TEMP_MAX, ZONES, Event, make_building_run, make_events

START = 100


def fire(zone="B", seconds=500, seed=1, **options):
    return make_building_run("test", [Event("fire", zone, START, seconds, **options)], seed=seed)


def first(flags):
    return int(np.argmax(flags)) if flags.any() else None


def test_smoke_arrives_before_fire():
    _, truth = fire(growth="fast")
    spread = [i for i in range(len(ZONES)) if truth.burning[:, i].any() and ZONES[i] != "B"]
    assert spread  # 옆 구역으로 번진 회차로 확인한다
    for i in spread:
        assert first(truth.air[:, i, SMOKE] > 0.1) < first(truth.burning[:, i])


def test_bigger_growth_is_hotter_and_heat_stays_possible():
    hottest = [fire(growth=growth, seconds=200)[1].air[:, 1, HEAT].max() for growth in ("slow", "medium", "fast")]
    assert hottest == sorted(hottest)
    assert hottest[-1] < 1100  # 실내 화재에서 나올 수 있는 온도


def test_closed_door_keeps_smoke_out(monkeypatch):
    result = []
    for is_open in (False, True):
        monkeypatch.setattr(building, "make_doors", lambda seconds, rng: {door: np.full(seconds, is_open) for door in DOORS})
        result.append(fire(zone="D", growth="fast")[1].air[:400, ZONES.index("H"), SMOKE].max())
    assert result[0] < result[1] / 5


def test_fire_dies_without_air(monkeypatch):
    monkeypatch.setattr(building, "make_doors", lambda seconds, rng: {door: np.zeros(seconds, dtype=bool) for door in DOORS})
    _, truth = fire(zone="H", growth="fast", seconds=700)
    burning = truth.burning[:, ZONES.index("H")]
    heat = truth.air[:, ZONES.index("H"), HEAT]
    assert burning.any() and heat[600:700].max() < heat.max() / 2  # 닫힌 방에서는 산소가 모자라 끄기 전에 약해진다


def test_burnt_sensor_stops_sending():
    run, truth = fire(growth="fast")
    node = run[run["zone"] == "B"]
    assert node["temp"].max() <= TEMP_MAX
    assert node["ts"].max() < run["ts"].max() - 100


@pytest.mark.parametrize("situation", LIVE_SITUATIONS)
def test_values_stay_in_range(situation):
    run, truth = make_building_run("test", make_events(situation, "E", np.random.default_rng(3)), seconds=600, seed=3)
    assert run[["smoke_raw", "gas_raw"]].min().min() >= 0 and run[["smoke_raw", "gas_raw"]].max().max() <= 4095
    assert run["hum"].between(0, 100).all()
    assert (truth.air[:, :, [SMOKE, GAS]] > -1e-6).all()
    assert run["ts"].is_monotonic_increasing
    if situation != "normal":
        assert (run["label"] != "normal").any()


def test_same_seed_gives_same_run():
    assert fire(seed=5)[0].equals(fire(seed=5)[0])
    assert not fire(seed=5)[0].equals(fire(seed=6)[0])


def test_cooking_alarm_is_not_fire_detection():
    """요리 구역에서 먼저 울린 경보는 화재를 찾은 것이 아니라 잘못 울린 것으로 센다."""
    events = [Event("cooking_smoke", "I", 60, 300), Event("fire", "B", 200, 400)]
    run, truth = make_building_run("test", events, seed=1)
    start = int(truth.hazard.any(axis=1).argmax())
    assert judge_alarms({"I": 100, "B": start + 20}, run, truth, "fire_cooking") == (20, True)
    assert judge_alarms({"B": start + 20}, run, truth, "fire_cooking") == (20, False)
    assert judge_alarms({"I": 100}, run, truth, "fire_cooking") == (None, True)
    assert judge_alarms({}, run, truth, "fire_cooking") == (None, False)
