"""가상 센서 데이터를 만든다.

지금은 구역 A의 노드 하나가 평소(normal)에 보내는 값만 만든다.

    센서값 = 기준선 + 드리프트(느린 변화) + 노이즈(매초 작은 흔들림)
"""

from pathlib import Path

import numpy as np
import pandas as pd

# 평소 센서값의 중심
BASELINE = {"temp": 24.0, "hum": 40.0, "smoke_raw": 640, "gas_raw": 812}

# 드리프트: 기준선에서 천천히 오르내리는 최대 폭
DRIFT_SIZE = {"temp": 0.5, "hum": 1.5, "smoke_raw": 15, "gas_raw": 15}
DRIFT_PERIOD_S = 1200  # 한 번 오르내리는 데 걸리는 시간(초)

# 노이즈: 매초 무작위로 흔들리는 정도(표준편차)
NOISE_SIZE = {"temp": 0.1, "hum": 0.3, "smoke_raw": 6, "gas_raw": 6}

ADC_MAX = 4095  # STM32 12비트 ADC의 최댓값
START_TS = 1767000000.0  # 시뮬레이션 시작 시각(유닉스 시간, 초)

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def make_sensor(name, seconds, rng):
    """센서 하나의 평소 값을 1초 간격으로 만든다."""
    t = np.arange(seconds)

    # 센서마다 시작 위치를 다르게 해서 모두 똑같이 움직이지 않게 한다.
    start = rng.uniform(0, 2 * np.pi)
    drift = DRIFT_SIZE[name] * np.sin(2 * np.pi * t / DRIFT_PERIOD_S + start)
    noise = rng.normal(0, NOISE_SIZE[name], seconds)

    return BASELINE[name] + drift + noise


def make_normal_run(run_id, seconds=600, seed=0, zone="A", node="A1"):
    """평소 상황 한 회차를 표(DataFrame)로 만든다. seed가 같으면 결과도 같다."""
    rng = np.random.default_rng(seed)

    temp = make_sensor("temp", seconds, rng)
    hum = make_sensor("hum", seconds, rng)
    smoke = make_sensor("smoke_raw", seconds, rng)
    gas = make_sensor("gas_raw", seconds, rng)

    return pd.DataFrame({
        "run_id": run_id,
        "node": node,
        "zone": zone,
        "ts": START_TS + np.arange(seconds),
        "temp": temp.round(1),
        "hum": hum.clip(0, 100).round(1),
        # ADC 값은 0~4095 사이의 정수다.
        "smoke_raw": smoke.round().clip(0, ADC_MAX).astype(int),
        "gas_raw": gas.round().clip(0, ADC_MAX).astype(int),
        "flame": 0,
        "label": "normal",
    })


def main():
    run = make_normal_run("normal_001", seed=1)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / "normal_001.csv"
    run.to_csv(path, index=False)

    print(f"저장: {path} ({len(run)}행)")
    print(run.head().to_csv(index=False))
    print(run[["temp", "hum", "smoke_raw", "gas_raw"]].describe().round(1))


if __name__ == "__main__":
    main()
