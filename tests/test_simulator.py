"""시뮬레이터가 약속한 형식과 범위의 값을 만드는지 확인한다."""

import numpy as np

from simulator import ADC_MAX, BASELINE, make_normal_run

COLUMNS = ["run_id", "node", "zone", "ts", "temp", "hum",
           "smoke_raw", "gas_raw", "flame", "label"]


def test_has_all_fields():
    run = make_normal_run("test", seconds=60)
    assert list(run.columns) == COLUMNS
    assert run.notna().all().all()


def test_one_row_per_second():
    run = make_normal_run("test", seconds=60)
    assert len(run) == 60
    assert (np.diff(run["ts"]) == 1).all()


def test_values_in_range():
    run = make_normal_run("test", seconds=3600)
    assert run["hum"].between(0, 100).all()
    for name in ["smoke_raw", "gas_raw"]:
        assert run[name].dtype == int
        assert run[name].between(0, ADC_MAX).all()


def test_normal_stays_near_baseline():
    run = make_normal_run("test", seconds=3600)
    # 드리프트가 여러 번 오르내리면 평균은 기준선으로 돌아온다.
    for name, baseline in BASELINE.items():
        assert abs(run[name].mean() - baseline) < 0.01 * baseline
    assert (run["flame"] == 0).all()
    assert (run["label"] == "normal").all()


def test_same_seed_gives_same_data():
    first = make_normal_run("test", seed=1)
    assert first.equals(make_normal_run("test", seed=1))
    assert not first.equals(make_normal_run("test", seed=2))
