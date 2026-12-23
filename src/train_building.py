"""건물 시뮬레이터(building.py)의 회차로 최종 모델을 학습한다. 실시간 추론이 이 모델을 쓴다.

회차마다 상황, 구역, 세기, 노이즈가 다르고, 다른 구역에서 다른 일이 함께 일어나기도 한다.
"""

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from building import LIVE_SITUATIONS, ZONES, make_building_run, make_events
from features import make_windows
from train import MODEL_PATH, STEP_S, train_model

BUILDING_MODEL_PATH = MODEL_PATH.with_name("random_forest_building.joblib")
FIRST_SEED = 30000  # 시험용 회차와 겹치지 않는 시드
RUNS = {"normal": 40, "fire": 80, "fire_cooking": 20, "smolder": 40, "gas_leak": 40, "cooking_smoke": 70}  # 나머지 상황은 25회차씩
OTHER = ["cold_air", "gas_heater", "sensor_fault"]  # 화재도 가스 누출도 아닌 드문 일은 "other" 하나로 묶는다


def make_training_run(situation, seed):
    """조건을 무작위로 섞은 회차 하나를 만들어 윈도우로 자른다."""
    rng = np.random.default_rng(seed)
    zone = str(rng.choice(ZONES))
    events = make_events(situation, zone, rng, start=int(rng.integers(90, 300)))
    if rng.random() < 0.3:  # 열에 셋은 다른 구역에서 해롭지 않은 일이 함께 일어난다
        extra = str(rng.choice(["cooking_smoke", "steam", "alcohol", "heat", "cold_air"]))
        other_zone = str(rng.choice([z for z in ZONES if z != zone]))
        events += make_events(extra, other_zone, rng, start=int(rng.integers(90, 500)))

    run, _ = make_building_run(f"{situation}_{seed}", events, seed=seed, noise_scale=rng.uniform(0.7, 3))
    # 아무 일도 없던 구역은 모두 비슷하므로 두 곳만 남긴다.
    busy = set(run[run["label"] != "normal"]["zone"]) | {event.zone for event in events}
    quiet = [z for z in ZONES if z not in busy]
    keep = busy | set(rng.permutation(quiet)[:2])
    windows = make_windows(run[run["zone"].isin(keep)], STEP_S)
    windows["label"] = windows["label"].replace(OTHER, "other")
    windows["recovery"] = False  # 정답이 실제 연기와 가스 농도로 정해지므로 회복 구간을 따로 뺄 필요가 없다
    return windows


def make_training_windows(first_seed=FIRST_SEED):
    jobs = [situation for situation in LIVE_SITUATIONS for _ in range(RUNS.get(situation, 25))]
    tables = Parallel(n_jobs=6)(delayed(make_training_run)(s, first_seed + i) for i, s in enumerate(jobs))
    return pd.concat(tables, ignore_index=True)


def main():
    windows = make_training_windows()
    model = train_model(windows)
    joblib.dump(model, BUILDING_MODEL_PATH, compress=3)
    print(f"학습 {windows['run_id'].nunique()}회차, 윈도우 {len(windows)}개")
    print(windows["label"].value_counts().to_string())
    print(f"모델 저장: {BUILDING_MODEL_PATH} ({BUILDING_MODEL_PATH.stat().st_size / 1e6:.1f}MB)")


if __name__ == "__main__":
    main()
