"""회차 분할과 모델 학습을 확인한다."""

import pandas as pd

from dataset import split_runs
from features import FEATURES, make_windows
from simulator import make_run
from train import train_model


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
