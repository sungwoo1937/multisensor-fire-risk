"""저장된 회차를 읽어 나누고, 어려운 조건의 새 회차를 만든다."""

import pandas as pd

from simulator import RAW_DIR, RISE, STRENGTH_RANGE, STUDY_NODES, make_run

LAST_TRAIN_RUN = 14  # 상황마다 1~14번 회차는 학습용, 15~20번 회차는 테스트용


def load_runs():
    """data/raw/의 모든 회차를 하나의 표로 읽는다."""
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit("데이터가 없습니다. 먼저 python src/simulator.py를 실행하세요.")
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    data["situation"] = data["run_id"].str[:-4]  # "fire_001" -> "fire"
    return data


def split_runs(data):
    """회차 번호로 학습용과 테스트용을 나눈다.

    한 회차의 행이 양쪽에 섞이면 거의 같은 값을 외워서 맞힐 수 있으므로,
    회차를 통째로 한쪽에만 넣는다.
    """
    number = data["run_id"].str[-3:].astype(int)  # "fire_015" -> 15
    is_train = number <= LAST_TRAIN_RUN
    return data[is_train].reset_index(drop=True), data[~is_train].reset_index(drop=True)


def make_hard_runs(first_seed, runs_per_situation=10,
                   noise_scale=1, fire_seconds=240, strength_range=STRENGTH_RANGE):
    """조건을 바꾼 새 회차들을 만든다. 용도마다 first_seed를 다르게 해서 회차가 겹치지 않게 한다."""
    zones = [node[0] for node in STUDY_NODES]
    runs = []
    for situation in RISE:
        for i in range(runs_per_situation):
            run = make_run(
                f"{situation}_{i + 1:03d}", situation, zone=zones[i % len(zones)],
                seed=first_seed + len(runs),
                stimulus=fire_seconds if situation == "fire" else None,
                noise_scale=noise_scale, strength_range=strength_range)
            runs.append(run.assign(situation=situation))
    return pd.concat(runs, ignore_index=True)
