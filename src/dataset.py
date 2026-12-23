"""저장된 회차를 읽는다."""

import pandas as pd

from simulator import RAW_DIR


def load_runs():
    """data/raw/의 모든 회차를 하나의 표로 읽는다."""
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit("데이터가 없습니다. 먼저 python src/simulator.py를 실행하세요.")
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    data["situation"] = data["run_id"].str[:-4]  # "fire_001" -> "fire"
    return data
