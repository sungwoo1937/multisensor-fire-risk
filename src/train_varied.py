"""노이즈, 화재 속도, 강도를 다양하게 섞은 데이터로 랜덤 포레스트를 다시 학습한다.

train.py의 모델은 노이즈가 늘 같은 데이터로 배워서, 노이즈가 커지면 평소도 화재라고 답했다.
모델 설정은 그대로 두고 학습 데이터만 바꾼다. 안전한 상황의 회복 구간도 학습에 넣는다.
"""

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from evaluate import FALSE_ALARMS
from features import make_windows
from simulator import RISE, STUDY_NODES, make_run
from train import MODEL_PATH, STEP_S, train_model

VARIED_MODEL_PATH = MODEL_PATH.with_name("random_forest_varied.joblib")

RUNS_PER_SITUATION = 30
FIRST_SEED = 3000  # 시뮬레이터의 회차(1~140), 비교용 회차(5000~)와 겹치지 않게 한다

# 회차마다 이 범위에서 무작위로 고른다.
NOISE_SCALE = (1, 4)
FIRE_SECONDS = (120, 480)
STRENGTH_RANGE = (0.5, 1.5)


def make_varied_runs(runs_per_situation=RUNS_PER_SITUATION):
    """조건이 회차마다 다른 학습용 회차들을 만든다."""
    rng = np.random.default_rng(FIRST_SEED)
    zones = [node[0] for node in STUDY_NODES]
    runs = []
    for situation in RISE:
        for i in range(runs_per_situation):
            fire_seconds = int(rng.integers(*FIRE_SECONDS, endpoint=True))
            runs.append(make_run(
                f"{situation}_{i + 1:03d}", situation, zone=zones[i % len(zones)],
                seed=FIRST_SEED + len(runs),
                stimulus=fire_seconds if situation == "fire" else None,
                noise_scale=rng.uniform(*NOISE_SCALE), strength_range=STRENGTH_RANGE))
    return runs


def keep_safe_recovery(windows):
    """안전한 상황의 회복 구간을 normal로 학습하도록 남긴다.

    빼 두면 알코올이 끝나고 가스가 천천히 줄어드는 모습을 가스 누출로 착각한다.
    화재와 가스 누출의 회복 구간은 계속 뺀다. 아직 위험한데 안전하다고 배우면 안 되기 때문이다.
    """
    situation = windows["run_id"].str[:-4]  # "alcohol_001"에서 "alcohol"만 남긴다
    safe = situation.isin(FALSE_ALARMS)
    return windows.assign(recovery=windows["recovery"] & ~safe)


def main():
    runs = make_varied_runs()
    windows = Parallel(n_jobs=4)(delayed(make_windows)(run, STEP_S) for run in runs)
    windows = keep_safe_recovery(pd.concat(windows, ignore_index=True))

    model = train_model(windows)
    VARIED_MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, VARIED_MODEL_PATH)
    print(f"학습 {len(runs)}회차, 윈도우 {(~windows['recovery']).sum()}개")
    print(f"모델 저장: {VARIED_MODEL_PATH} ({VARIED_MODEL_PATH.stat().st_size / 1e6:.1f}MB)")


if __name__ == "__main__":
    main()
