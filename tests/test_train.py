"""회차 분할과 모델 학습을 확인한다."""

import pandas as pd

from dataset import split_runs
from features import FEATURES, make_windows
from simulator import make_run
from train import train_model
from train_varied import NOISE_SCALE, keep_safe_recovery, make_varied_runs


def test_split_keeps_runs_whole():
    ids = [f"{s}_{i:03d}" for s in ["fire", "normal"] for i in range(1, 21)]
    data = pd.DataFrame({"run_id": [run_id for run_id in ids for _ in range(3)]})
    train, test = split_runs(data)
    assert set(train["run_id"]).isdisjoint(test["run_id"])
    assert len(train) + len(test) == len(data)
    assert test["run_id"].nunique() == 12  # 상황마다 6회차
    assert "fire_014" in set(train["run_id"]) and "fire_015" in set(test["run_id"])


def test_model_learns_fire_from_other_runs():
    runs = [make_run(f"{s}_{i:03d}", s, seed=i) for s in ["fire", "normal"] for i in range(1, 4)]
    model = train_model(make_windows(pd.concat(runs, ignore_index=True), step=5))

    new_run = make_run("fire_099", "fire", zone="C", seed=99, missing_rate=0)
    windows = make_windows(new_run, step=5)
    windows["answer"] = model.predict(windows[FEATURES])
    t = windows["ts"] - new_run["ts"].min()

    late_fire = windows[(windows["zone"] == "C") & (t >= 250) & (t < 360)]
    assert (late_fire["answer"] == "fire").all()
    assert (windows[windows["zone"] != "C"]["answer"] == "normal").mean() > 0.95


def test_varied_runs_differ_in_noise_and_fire_length():
    runs = make_varied_runs(runs_per_situation=4)
    assert len({run["run_id"].iloc[0] for run in runs}) == 7 * 4

    # 평소 회차의 1초 전 값과의 차이로 노이즈 크기를 가늠한다.
    noise = [run[run["node"] == "A1"]["smoke_raw"].diff().std() for run in runs
             if run["run_id"].iloc[0].startswith("normal")]
    assert NOISE_SCALE[0] <= max(noise) / min(noise) <= NOISE_SCALE[1] + 0.5
    assert len({round(value) for value in noise}) > 1

    fire_seconds = [(run["label"] == "fire").sum() for run in runs]
    assert len(set(fire_seconds) - {0}) == 4  # 화재 회차 4개의 길이가 모두 다르다


def test_only_safe_recovery_is_kept_for_training():
    windows = pd.DataFrame({
        "run_id": ["alcohol_001", "alcohol_001", "fire_001", "gas_leak_001"],
        "recovery": [False, True, True, True]})
    assert keep_safe_recovery(windows)["recovery"].tolist() == [False, False, True, True]
