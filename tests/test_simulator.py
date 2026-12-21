"""시뮬레이터가 약속한 형식과 범위의 값을 만드는지 확인한다."""

import numpy as np
import pytest

from simulator import ADC_MAX, BASELINE, RISE, make_run

COLUMNS = ["run_id", "node", "zone", "ts", "temp", "hum",
           "smoke_raw", "gas_raw", "flame", "label"]


# 아래 세 테스트는 RISE에 있는 모든 상황에 대해 한 번씩 실행된다.
@pytest.mark.parametrize("situation", RISE)
def test_has_all_fields(situation):
    run = make_run("test", situation)
    assert list(run.columns) == COLUMNS
    assert run.notna().all().all()


@pytest.mark.parametrize("situation", RISE)
def test_one_row_per_second(situation):
    run = make_run("test", situation, before=10, stimulus=20, recovery=30)
    assert len(run) == 60
    assert (np.diff(run["ts"]) == 1).all()


@pytest.mark.parametrize("situation", RISE)
def test_values_in_range(situation):
    for seed in range(20):
        run = make_run("test", situation, seed=seed)
        assert run["hum"].between(0, 100).all()
        assert run["flame"].isin([0, 1]).all()
        for name in ["smoke_raw", "gas_raw"]:
            assert run[name].dtype == int
            assert run[name].between(0, ADC_MAX).all()


def test_same_seed_gives_same_data():
    first = make_run("test", "fire", seed=1)
    assert first.equals(make_run("test", "fire", seed=1))
    assert not first.equals(make_run("test", "fire", seed=2))


def test_normal_stays_near_baseline():
    run = make_run("test", "normal", before=3600, stimulus=0, recovery=0)
    # 드리프트가 여러 번 오르내리면 평균은 기준선으로 돌아온다.
    for name, baseline in BASELINE.items():
        assert abs(run[name].mean() - baseline) < 0.01 * baseline
    assert (run["flame"] == 0).all()
    assert (run["label"] == "normal").all()


def test_fire_label_only_in_stimulus():
    run = make_run("test", "fire", before=100, stimulus=200, recovery=300)
    assert (run["label"][:100] == "normal").all()
    assert (run["label"][100:300] == "fire").all()
    assert (run["label"][300:] == "normal").all()


def test_fire_rises_then_recovers():
    for seed in range(20):
        run = make_run("test", "fire", seed=seed, before=100, stimulus=200, recovery=300)
        for name in ["temp", "smoke_raw", "gas_raw"]:
            before = run[name][:100].mean()
            peak = run[name][290:300].mean()
            end = run[name][590:].mean()
            assert peak > before * 1.3
            # 끝날 때는 올라간 양의 10%도 남지 않는다.
            assert end - before < 0.1 * (peak - before)


def test_flame_only_late_in_fire():
    run = make_run("test", "fire", before=100, stimulus=200, recovery=300)
    assert (run["flame"][:200] == 0).all()  # 정상 구간과 자극 전반
    assert (run["flame"][250:300] == 1).all()  # 자극 후반
    assert (run["flame"][300:] == 0).all()  # 회복 구간
