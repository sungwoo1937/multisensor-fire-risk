"""저장된 회차를 읽고 학습용과 테스트용으로 나눈다."""

import pandas as pd

from simulator import RAW_DIR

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
