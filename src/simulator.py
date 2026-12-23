"""가상 센서 데이터를 만든다.

구역마다 노드가 하나씩 있다. 학습과 비교에 쓰는 회차는 구역 4개(A~D)로 만들고,
실시간으로 보낼 때는 평면도의 모든 구역을 쓴다.
한 회차에서 사건은 한 구역에서만 일어나고, 나머지 구역은 평소 상태다.

    센서값 = 평소 값(기준선 + 드리프트 + 노이즈) + 상승폭 × 자극 세기

한 회차는 세 구간으로 이어진다.

    정상 구간(세기 0) → 자극 구간(0에서 1로 상승) → 회복 구간(다시 0으로 감소)
"""

from pathlib import Path

import numpy as np
import pandas as pd

SENSORS = ["temp", "hum", "smoke_raw", "gas_raw"]

# 노드별 기준선: 평소 센서값의 중심. 같은 센서라도 노드마다 조금씩 다르다.
BASELINE = {
    "A1": {"temp": 24.0, "hum": 40.0, "smoke_raw": 640, "gas_raw": 812},
    "B1": {"temp": 23.2, "hum": 43.0, "smoke_raw": 560, "gas_raw": 900},
    "C1": {"temp": 25.1, "hum": 37.5, "smoke_raw": 730, "gas_raw": 745},
    "D1": {"temp": 24.5, "hum": 41.5, "smoke_raw": 605, "gas_raw": 860},
    # 아래 노드는 학습 데이터에 없다. 모델이 처음 보는 노드다.
    "E1": {"temp": 24.8, "hum": 38.5, "smoke_raw": 590, "gas_raw": 780},
    "F1": {"temp": 23.5, "hum": 42.0, "smoke_raw": 680, "gas_raw": 835},
    "G1": {"temp": 23.8, "hum": 41.0, "smoke_raw": 625, "gas_raw": 790},
    "H1": {"temp": 22.9, "hum": 39.0, "smoke_raw": 575, "gas_raw": 925},
    "I1": {"temp": 25.6, "hum": 45.0, "smoke_raw": 760, "gas_raw": 890},
    "J1": {"temp": 22.6, "hum": 44.0, "smoke_raw": 650, "gas_raw": 815},
}

# 학습과 비교에 쓰는 노드. 바꾸면 데이터가 모두 달라져 지금까지의 결과와 비교할 수 없다.
STUDY_NODES = ["A1", "B1", "C1", "D1"]

# 드리프트: 기준선에서 천천히 오르내리는 최대 폭
DRIFT_SIZE = {"temp": 0.5, "hum": 1.5, "smoke_raw": 15, "gas_raw": 15}
DRIFT_PERIOD_S = 1200  # 한 번 오르내리는 데 걸리는 시간(초)

# 노이즈: 매초 무작위로 흔들리는 정도(표준편차)
NOISE_SIZE = {"temp": 0.1, "hum": 0.3, "smoke_raw": 6, "gas_raw": 6}

# 상황별 상승폭: 자극 세기가 1일 때 평소 값에 더해지는 양
RISE = {
    "normal": {"temp": 0, "hum": 0, "smoke_raw": 0, "gas_raw": 0},
    "fire": {"temp": 15, "hum": -8, "smoke_raw": 1500, "gas_raw": 800},
    "gas_leak": {"temp": 0, "hum": 0, "smoke_raw": 0, "gas_raw": 1000},
    # 아래는 화재가 아닌데 경보가 울리기 쉬운 상황이다.
    "cooking_smoke": {"temp": 4, "hum": 0, "smoke_raw": 1000, "gas_raw": 100},
    "steam": {"temp": 1, "hum": 35, "smoke_raw": 250, "gas_raw": 0},
    "alcohol": {"temp": 0, "hum": 0, "smoke_raw": 0, "gas_raw": 900},
    "heat": {"temp": 14, "hum": -6, "smoke_raw": 20, "gas_raw": 0},
}

# 상황별 자극 구간의 길이(초). 알코올만 짧게 튄다.
STIMULUS_S = {
    "normal": 240,
    "fire": 240,
    "gas_leak": 240,
    "cooking_smoke": 240,
    "steam": 240,
    "alcohol": 20,
    "heat": 240,
}

# 자극 구간 중 세기가 1까지 오르는 데 쓰는 비율. 작을수록 급하게 오르고, 남은 시간은 1을 유지한다.
RISE_PART = {
    "normal": 1.0,
    "fire": 1.0,
    "gas_leak": 0.8,
    "cooking_smoke": 0.5,
    "steam": 0.1,
    "alcohol": 0.25,
    "heat": 0.3,
}

# 모델이 배우지 않은 상황. 이상 탐지를 시험할 때만 쓰고, 학습 데이터(RISE)에는 넣지 않는다.
UNSEEN_RISE = {
    "smolder": {"temp": 1, "hum": 0, "smoke_raw": 500, "gas_raw": 900},  # 훈소: 불꽃 없이 천천히 탐
    "cold_air": {"temp": -8, "hum": -10, "smoke_raw": 0, "gas_raw": 0},  # 창문이 열려 찬 공기가 들어옴
    "gas_heater": {"temp": 10, "hum": 15, "smoke_raw": 0, "gas_raw": 400},  # 환기 없이 켠 가스 난로
    "sensor_fault": {"temp": 0, "hum": 0, "smoke_raw": 0, "gas_raw": -700},  # 가스 센서가 고장 나 값이 떨어짐
}
UNSEEN_STIMULUS_S = 240
UNSEEN_RISE_PART = 0.5

FLAME_LEVEL = 0.6  # 화재에서 자극 세기가 이 값을 넘으면 불꽃 센서가 1이 된다
RECOVERY_S = 60  # 회복이 빠른 정도. 이 시간마다 세기가 약 37%로 줄어든다

MISSING_RATE = 0.01  # 메시지가 도착하지 않아 행이 통째로 빠지는 비율
RUNS_PER_SITUATION = 20  # 상황마다 만들 회차 수

# 회차마다 자극의 강도를 이 범위에서 무작위로 고른다. 1이면 RISE의 상승폭 그대로다.
STRENGTH_RANGE = (0.7, 1.3)

ADC_MAX = 4095  # STM32 12비트 ADC의 최댓값
START_TS = 1767000000.0  # 시뮬레이션 시작 시각(유닉스 시간, 초)

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def make_sensor(node, name, seconds, rng, noise_scale=1):
    """센서 하나의 평소 값을 1초 간격으로 만든다."""
    t = np.arange(seconds)

    # 센서마다 시작 위치를 다르게 해서 모두 똑같이 움직이지 않게 한다.
    start = rng.uniform(0, 2 * np.pi)
    drift = DRIFT_SIZE[name] * np.sin(2 * np.pi * t / DRIFT_PERIOD_S + start)
    noise = rng.normal(0, NOISE_SIZE[name] * noise_scale, seconds)

    return BASELINE[node][name] + drift + noise


def make_level(before, stimulus, recovery, rise_part):
    """시간에 따른 자극 세기(0~1)를 만든다."""
    return np.concatenate([
        np.zeros(before),
        np.linspace(0, 1 / rise_part, stimulus).clip(0, 1),
        np.exp(-np.arange(1, recovery + 1) / RECOVERY_S),
    ])


def make_node(node, situation, before, stimulus, recovery, rng,
              noise_scale=1, strength_range=STRENGTH_RANGE):
    """노드 하나가 한 회차 동안 보내는 값을 표(DataFrame)로 만든다."""
    seconds = before + stimulus + recovery
    t = np.arange(seconds)

    values = {name: make_sensor(node, name, seconds, rng, noise_scale) for name in SENSORS}

    # 회차마다 자극의 강도를 조금씩 다르게 한다.
    strength = rng.uniform(*strength_range)
    level = make_level(before, stimulus, recovery, RISE_PART.get(situation, UNSEEN_RISE_PART))
    rise = RISE.get(situation) or UNSEEN_RISE[situation]
    for name in SENSORS:
        values[name] = values[name] + rise[name] * strength * level

    # 상황 이름은 자극 구간에만 붙이고, 앞뒤 구간은 normal로 둔다.
    in_stimulus = (t >= before) & (t < before + stimulus)
    label = np.where(in_stimulus, situation, "normal")

    flame = (label == "fire") & (level > FLAME_LEVEL)

    return pd.DataFrame({
        "node": node,
        "zone": node[0],  # "A1"의 첫 글자가 구역 이름이다.
        "ts": START_TS + t,
        "temp": values["temp"].round(1),
        "hum": values["hum"].clip(0, 100).round(1),
        # ADC 값은 0~4095 사이의 정수다.
        "smoke_raw": values["smoke_raw"].round().clip(0, ADC_MAX).astype(int),
        "gas_raw": values["gas_raw"].round().clip(0, ADC_MAX).astype(int),
        "flame": flame.astype(int),
        "label": label,
    })


def make_run(run_id, situation, zone="A", seed=0,
             before=120, stimulus=None, recovery=240, missing_rate=MISSING_RATE,
             noise_scale=1, strength_range=STRENGTH_RANGE, nodes=STUDY_NODES):
    """nodes에 있는 모든 노드의 한 회차를 표로 만든다. seed가 같으면 결과도 같다.

    situation은 RISE나 UNSEEN_RISE에 있는 상황 이름이고, zone은 그 상황이 일어나는 구역이다.
    before, stimulus, recovery는 각 구간의 길이(초)다.
    stimulus를 정하지 않으면 STIMULUS_S에 있는 길이를 쓴다.
    noise_scale과 strength_range는 더 어려운 데이터를 만들 때 바꾼다.
    """
    if stimulus is None:
        stimulus = STIMULUS_S.get(situation, UNSEEN_STIMULUS_S)
    if zone not in [node[0] for node in nodes]:
        raise ValueError(f"구역 {zone}에는 노드가 없습니다.")

    rng = np.random.default_rng(seed)
    tables = []
    for node in nodes:
        node_situation = situation if node[0] == zone else "normal"
        tables.append(make_node(node, node_situation, before, stimulus, recovery, rng,
                                noise_scale, strength_range))

    # 실제로 메시지가 도착하는 순서처럼 시간순으로 섞는다.
    run = pd.concat(tables).sort_values(["ts", "node"], ignore_index=True)
    run.insert(0, "run_id", run_id)

    # 통신이 가끔 끊기는 것처럼 일부 행을 무작위로 뺀다.
    arrived = rng.random(len(run)) >= missing_rate
    return run[arrived].reset_index(drop=True)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zones = [node[0] for node in STUDY_NODES]
    summary = {}
    seed = 0

    for situation in RISE:
        rows = 0
        for i in range(RUNS_PER_SITUATION):
            seed += 1  # 회차마다 다른 시드를 써서 모두 다른 데이터가 되게 한다.
            zone = zones[i % len(zones)]  # 사건 구역을 A, B, C, D 순서로 돌린다.
            run_id = f"{situation}_{i + 1:03d}"

            run = make_run(run_id, situation, zone=zone, seed=seed)
            run.to_csv(RAW_DIR / f"{run_id}.csv", index=False)
            rows += len(run)
        summary[situation] = {"runs": RUNS_PER_SITUATION, "rows": rows}

    print(f"{RAW_DIR}에 {seed}개 회차를 저장했다.")
    print(pd.DataFrame(summary).T)


if __name__ == "__main__":
    main()
