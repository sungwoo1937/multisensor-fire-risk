"""임계값 규칙과 랜덤 포레스트를 같은 회차로 비교한다.

먼저 simulator.py, train.py, train_varied.py를 차례로 실행해야 한다.
"""

import time

import joblib
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from alarm import HOLD_S, hold_alarm
from baseline import THRESHOLDS, fire_alarm
from dataset import load_runs, make_hard_runs, split_runs
from evaluate import DANGER, FALSE_ALARMS, evaluate
from features import FEATURES, SENSORS, WINDOW_S, make_windows, window_features
from simulator import RISE
from train import MODEL_PATH
from train_varied import VARIED_MODEL_PATH

# 학습용(1~140, 3000~3209), 선택용(7000~7069) 회차와 겹치지 않게 한다. 11000번대는 이전 모델을 시험할 때 썼다.
TEST_SEED = 12000

# 두 모델의 학습 범위를 모두 벗어난 조건들.
# 다양한 데이터의 학습 범위는 노이즈 1~4배, 화재 120~480초, 강도 0.5~1.5다.
HARD_CONDITIONS = {
    "노이즈 5배": {"noise_scale": 5},
    "노이즈 8배": {"noise_scale": 8},
    "아주 느린 화재": {"fire_seconds": 720},
    "다양한 강도": {"strength_range": (0.4, 1.6)},
    "셋 모두": {"noise_scale": 5, "fire_seconds": 720, "strength_range": (0.4, 1.6)},
}

METHOD_NAMES = {"rule": "임계값 규칙", "ai": "랜덤 포레스트", "ai_varied": "랜덤 포레스트(다양한 데이터)",
                "ai_held": f"  + {HOLD_S}초 이어질 때만 경보"}


def add_alarms(data, models):
    """매초 윈도우를 만들고 규칙과 AI의 화재 경보를 나란히 붙인다."""
    windows = make_windows(data, step=1)
    for name, model in models.items():
        answer = pd.Series(model.predict(windows[FEATURES]))
        windows[name] = answer == "fire"
        windows[f"{name}_danger"] = answer.isin(DANGER)
    windows["ai_held"] = hold_alarm(windows, windows["ai_varied"], HOLD_S)
    windows["ai_held_danger"] = windows["ai_varied_danger"]  # 15초 유지는 화재 경보에만 적용한다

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

    # 안전한 상황에서 화재나 가스 누출이라고 답한 시간. 회복 구간도 넣는다. 규칙은 화재 경보만 있다.
    safe = windows[windows["situation"].isin(FALSE_ALARMS)]
    danger = safe.get(f"{name}_danger", safe[name])
    result["위험 오답(초/회차)"] = round(danger.sum() / safe["run_id"].nunique(), 1)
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
        datasets[name] = make_hard_runs(TEST_SEED, **options)

    # 윈도우가 많아서 조건들을 동시에 계산한다.
    tables = Parallel(n_jobs=len(datasets))(delayed(compare)(data, models) for data in datasets.values())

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
