"""임계값 규칙과 랜덤 포레스트 두 가지를 같은 회차로 비교한다.

먼저 simulator.py, train.py, train_varied.py를 차례로 실행해야 한다.
"""

import time

import joblib
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from baseline import THRESHOLDS, fire_alarm
from dataset import load_runs, split_runs
from evaluate import evaluate
from features import FEATURES, SENSORS, WINDOW_S, make_windows, window_features
from simulator import BASELINE, RISE, STRENGTH_RANGE, make_run
from train import MODEL_PATH
from train_varied import VARIED_MODEL_PATH

RUNS_PER_CONDITION = 10  # 어려운 조건마다 상황별로 만들 회차 수
FIRST_SEED = 5000  # 학습 데이터(시드 1~140, 3000~3209)와 겹치지 않게 한다

# 두 모델의 학습 범위를 모두 벗어난 조건들.
# 다양한 데이터의 학습 범위는 노이즈 1~4배, 화재 120~480초, 강도 0.5~1.5다.
HARD_CONDITIONS = {
    "노이즈 5배": {"noise_scale": 5},
    "노이즈 8배": {"noise_scale": 8},
    "아주 느린 화재": {"fire_seconds": 720},
    "다양한 강도": {"strength_range": (0.4, 1.6)},
    "셋 모두": {"noise_scale": 5, "fire_seconds": 720, "strength_range": (0.4, 1.6)},
}

METHOD_NAMES = {"rule": "임계값 규칙", "ai": "랜덤 포레스트", "ai_varied": "랜덤 포레스트(다양한 데이터)"}


def make_hard_runs(noise_scale=1, fire_seconds=240, strength_range=STRENGTH_RANGE):
    """어려운 조건의 새 회차들을 만든다."""
    zones = [node[0] for node in BASELINE]
    runs = []
    for situation in RISE:
        for i in range(RUNS_PER_CONDITION):
            run = make_run(
                f"{situation}_{i + 1:03d}", situation, zone=zones[i % len(zones)],
                seed=FIRST_SEED + len(runs),
                stimulus=fire_seconds if situation == "fire" else None,
                noise_scale=noise_scale, strength_range=strength_range)
            runs.append(run.assign(situation=situation))
    return pd.concat(runs, ignore_index=True)


def add_alarms(data, models):
    """매초 윈도우를 만들고 규칙과 AI의 화재 경보를 나란히 붙인다."""
    windows = make_windows(data, step=1)
    for name, model in models.items():
        windows[name] = model.predict(windows[FEATURES]) == "fire"

    rule = data[["run_id", "node", "ts", "situation"]].copy()
    rule["rule"] = fire_alarm(data, THRESHOLDS, min_sensors=2)
    return windows.merge(rule, on=["run_id", "node", "ts"])


def score(windows, name):
    """METHOD_NAMES에 있는 한 방식의 성적을 구한다."""
    used = windows[~windows["recovery"]]  # F1은 회복 구간을 빼고 계산한다
    result = {"화재 F1": round(f1_score(used["label"] == "fire", used[name]), 3)}
    result.update(evaluate(windows, windows[name]))
    normal = windows[windows["situation"] == "normal"]
    result["평소에 울림"] = normal[normal[name]]["run_id"].nunique()
    return result


def compare(data, models):
    """모든 방식의 성적을 표로 만든다."""
    windows = add_alarms(data, models)
    return pd.DataFrame({title: score(windows, name) for name, title in METHOD_NAMES.items()}).T


def measure_time(data, model, repeat=200):
    """윈도우 하나의 특징을 뽑고 판단하는 데 걸리는 평균 시간(ms)을 잰다."""
    window = data[data["node"] == "A1"].head(WINDOW_S)
    ts = window["ts"].to_numpy()
    rise = window[SENSORS].to_numpy()
    flame = window["flame"].to_numpy()
    start = time.perf_counter()
    for _ in range(repeat):
        features = window_features(ts, rise, flame)
        model.predict(pd.DataFrame([features])[FEATURES])
    return (time.perf_counter() - start) / repeat * 1000


def main():
    pd.set_option("display.unicode.east_asian_width", True)
    pd.set_option("display.width", 200)
    models = {"ai": joblib.load(MODEL_PATH), "ai_varied": joblib.load(VARIED_MODEL_PATH)}
    for model in models.values():
        model.n_jobs = 1  # 윈도우를 하나씩 판단할 때는 나눠서 계산하는 준비 시간이 더 걸린다

    _, test_data = split_runs(load_runs())
    datasets = {"기본 (테스트 회차)": test_data}
    for name, options in HARD_CONDITIONS.items():
        datasets[name] = make_hard_runs(**options)

    # 윈도우가 많아서 조건 4개를 동시에 계산한다.
    tables = Parallel(n_jobs=4)(delayed(compare)(data, models) for data in datasets.values())

    for (name, data), table in zip(datasets.items(), tables):
        runs = data["run_id"].nunique() // len(RISE)
        print(f"\n[{name}] 화재 {runs}회차, 오경보 상황 {runs * 4}회차, 평소 {runs}회차")
        print(table.round({"평균 지연(초)": 1}).to_string())

    print("\n윈도우 하나를 판단하는 시간")
    for name, model in models.items():
        print(f"{METHOD_NAMES[name]}: {measure_time(test_data, model):.1f}ms")

    start = time.perf_counter()
    fire_alarm(test_data, THRESHOLDS, min_sensors=2)
    rule_ms = (time.perf_counter() - start) / len(test_data) * 1000
    print(f"임계값 규칙: {rule_ms:.4f}ms (한꺼번에 계산해 행 수로 나눈 값)")


if __name__ == "__main__":
    main()
