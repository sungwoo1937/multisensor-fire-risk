"""시뮬레이터가 약속한 형식과 범위의 값을 만드는지 확인한다."""

import numpy as np
import pytest

from floor_plan import EDGES, EXITS
from simulator import (ADC_MAX, BASELINE, RISE, SENSORS, SPREAD_BURN_S, SPREAD_RANDOM, SPREAD_S_PER_M,
                       STUDY_NODES, make_run, make_spread_run, spread_delays)

ZONES = ["A", "B", "C", "D"]
FALSE_ALARMS = ["cooking_smoke", "steam", "alcohol", "heat"]
COLUMNS = ["run_id", "node", "zone", "ts", "temp", "hum",
           "smoke_raw", "gas_raw", "flame", "label"]


def make_full_run(*args, **kwargs):
    """행을 세기 쉽도록 값 누락이 없는 회차를 만든다."""
    return make_run(*args, missing_rate=0, **kwargs)


def pick_zone(run, zone):
    """한 구역의 행만 골라 시간순으로 0번부터 번호를 다시 붙인다."""
    return run[run["zone"] == zone].reset_index(drop=True)


def biggest_change(situation, name):
    """사건 구역의 센서가 정상 구간 평균에서 가장 크게 올라간 양을 구한다."""
    run = pick_zone(make_full_run("test", situation, seed=3), "A")
    return run[name].max() - run[name][:120].mean()


# --- 형식과 범위: RISE에 있는 모든 상황에 대해 한 번씩 실행된다 ---

@pytest.mark.parametrize("situation", RISE)
def test_has_all_fields(situation):
    run = make_full_run("test", situation)
    assert list(run.columns) == COLUMNS
    assert run.notna().all().all()


@pytest.mark.parametrize("situation", RISE)
def test_every_zone_has_one_row_per_second(situation):
    run = make_full_run("test", situation, before=10, stimulus=20, recovery=30)
    assert len(run) == 60 * len(ZONES)
    for zone in ZONES:
        one = pick_zone(run, zone)
        assert len(one) == 60
        assert (np.diff(one["ts"]) == 1).all()


@pytest.mark.parametrize("situation", RISE)
def test_values_in_range(situation):
    for seed in range(20):
        run = make_full_run("test", situation, zone=ZONES[seed % 4], seed=seed)
        assert run["hum"].between(0, 100).all()
        assert run["flame"].isin([0, 1]).all()
        for name in ["smoke_raw", "gas_raw"]:
            assert run[name].dtype == int
            assert run[name].between(0, ADC_MAX).all()


def test_same_seed_gives_same_data():
    first = make_full_run("test", "fire", seed=1)
    assert first.equals(make_full_run("test", "fire", seed=1))
    assert not first.equals(make_full_run("test", "fire", seed=2))


# --- 구역 ---

def test_normal_stays_near_each_node_baseline():
    run = make_full_run("test", "normal", before=3600, stimulus=0, recovery=0)
    # 드리프트가 여러 번 오르내리면 평균은 기준선으로 돌아온다.
    for node in STUDY_NODES:
        baseline = BASELINE[node]
        one = run[run["node"] == node]
        for name in SENSORS:
            assert abs(one[name].mean() - baseline[name]) < 0.01 * baseline[name]
    assert (run["flame"] == 0).all()
    assert (run["label"] == "normal").all()


@pytest.mark.parametrize("fire_zone", ZONES)
def test_fire_stays_in_its_zone(fire_zone):
    run = make_full_run("test", "fire", zone=fire_zone)
    for zone in ZONES:
        one = pick_zone(run, zone)
        if zone == fire_zone:
            assert (one["label"] == "fire").sum() == 240
        else:
            assert (one["label"] == "normal").all()
            assert (one["flame"] == 0).all()
            assert one["smoke_raw"].max() < BASELINE[zone + "1"]["smoke_raw"] + 100


# --- 화재 ---

def test_fire_label_only_in_stimulus():
    run = pick_zone(make_full_run("test", "fire", before=100, stimulus=200, recovery=300), "A")
    assert (run["label"][:100] == "normal").all()
    assert (run["label"][100:300] == "fire").all()
    assert (run["label"][300:] == "normal").all()


def test_fire_rises_then_recovers():
    for seed in range(20):
        run = make_full_run("test", "fire", seed=seed, before=100, stimulus=200, recovery=300)
        run = pick_zone(run, "A")
        for name in ["temp", "smoke_raw", "gas_raw"]:
            before = run[name][:100].mean()
            peak = run[name][290:300].mean()
            end = run[name][590:].mean()
            assert peak > before * 1.3
            # 끝날 때는 올라간 양의 10%도 남지 않는다.
            assert end - before < 0.1 * (peak - before)


def test_flame_only_late_in_fire():
    run = pick_zone(make_full_run("test", "fire", before=100, stimulus=200, recovery=300), "A")
    assert (run["flame"][:200] == 0).all()  # 정상 구간과 자극 전반
    assert (run["flame"][250:300] == 1).all()  # 자극 후반
    assert (run["flame"][300:] == 0).all()  # 회복 구간


# --- 화재가 아닌 상황 ---

@pytest.mark.parametrize("situation", FALSE_ALARMS + ["gas_leak"])
def test_other_situations_have_label_but_no_flame(situation):
    run = make_full_run("test", situation)
    assert set(run["label"]) == {"normal", situation}
    assert (run["flame"] == 0).all()


def test_each_situation_moves_its_own_sensor():
    # 조리 연기: 연기는 크게, 가스는 약하게 오른다.
    assert biggest_change("cooking_smoke", "smoke_raw") > 500
    assert biggest_change("cooking_smoke", "gas_raw") < 200
    # 스팀: 습도가 크게 오른다.
    assert biggest_change("steam", "hum") > 20
    assert biggest_change("steam", "temp") < 3
    # 드라이기·난방: 온도만 오른다.
    assert biggest_change("heat", "temp") > 8
    assert biggest_change("heat", "smoke_raw") < 100
    assert biggest_change("heat", "gas_raw") < 100
    # 알코올과 가스 누출: 가스만 오른다.
    for situation in ["alcohol", "gas_leak"]:
        assert biggest_change(situation, "gas_raw") > 500
        assert biggest_change(situation, "smoke_raw") < 100
        assert biggest_change(situation, "temp") < 2


def test_alcohol_is_short_but_gas_leak_lasts():
    alcohol = make_full_run("test", "alcohol")
    gas_leak = make_full_run("test", "gas_leak")
    assert (alcohol["label"] == "alcohol").sum() == 20
    assert (gas_leak["label"] == "gas_leak").sum() == 240


# --- 값 누락 ---

def test_about_one_percent_is_missing():
    rows = 0
    full_rows = 0
    for seed in range(20):
        rows += len(make_run("test", "fire", seed=seed))
        full_rows += len(make_full_run("test", "fire", seed=seed))
    assert 0.005 < 1 - rows / full_rows < 0.015


def test_missing_only_removes_rows():
    run = make_run("test", "fire", seed=1)
    full = make_full_run("test", "fire", seed=1)
    # 남은 행의 값은 누락이 없을 때와 똑같다.
    kept = full.merge(run[["node", "ts"]], on=["node", "ts"])
    assert run.equals(kept)
    assert run.notna().all().all()


# --- 평면도의 모든 구역 ---

def test_live_run_has_every_node():
    run = make_run("live", "fire", zone="G", nodes=list(BASELINE), missing_rate=0)
    assert set(run["node"]) == set(BASELINE)
    assert set(run[run["label"] == "fire"]["zone"]) == {"G"}


def test_event_zone_must_have_a_node():
    with pytest.raises(ValueError):
        make_run("test", "fire", zone="G")


# --- 번지는 화재 ---

def test_fire_reaches_every_zone_through_corridors():
    delays = spread_delays("D", np.random.default_rng(1))
    assert delays["D"] == 0
    assert set(delays) == {node[0] for node in BASELINE}
    slowest = SPREAD_S_PER_M * SPREAD_RANDOM[1]
    for (a, b), distance in EDGES.items():
        if a not in EXITS and b not in EXITS:  # 이웃한 구역보다 통로 하나를 지나는 시간 넘게 늦을 수 없다
            assert abs(delays[a] - delays[b]) <= distance * slowest


def test_spread_fire_starts_one_by_one_and_stops_together():
    run = make_spread_run("test", zone="D", seed=1, missing_rate=0)
    t = run["ts"] - run["ts"].min()
    burning = t[run["label"] == "fire"].groupby(run["zone"])
    start, end = burning.min().sort_values(), burning.max()

    assert start.index[0] == "D" and start.iloc[0] == 120
    assert start.is_unique and len(start) > 3
    assert set(end) == {120 + SPREAD_BURN_S - 1}  # 모든 구역에서 동시에 꺼지기 시작한다

    calm = run[~run["zone"].isin(start.index)]  # 불이 닿지 않은 구역은 평소 값이다
    assert len(calm) > 0
    assert (calm.groupby("zone")["smoke_raw"].max() - calm.groupby("zone")["smoke_raw"].min()).max() < 100
    assert run.equals(make_spread_run("test", zone="D", seed=1, missing_rate=0))
