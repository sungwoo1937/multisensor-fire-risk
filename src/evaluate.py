"""화재 경보의 오경보 횟수와 감지 지연을 잰다."""

import pandas as pd

from baseline import THRESHOLDS, fire_alarm
from simulator import RAW_DIR

FALSE_ALARMS = ["cooking_smoke", "steam", "alcohol", "heat"]

# 이름: (센서별 기준, 경보에 필요한 센서 수)
RULES = {
    "온도만": ({"temp": 5}, 1),
    "연기만": ({"smoke_raw": 500}, 1),
    "가스만": ({"gas_raw": 300}, 1),
    "하나라도": (THRESHOLDS, 1),
    "두 개 이상": (THRESHOLDS, 2),
}


def load_runs():
    """data/raw/의 모든 회차를 하나의 표로 읽는다."""
    files = sorted(RAW_DIR.glob("*.csv"))
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    data["situation"] = data["run_id"].str[:-4]  # "fire_001" -> "fire"
    return data


def count_alarm_runs(data, alarm):
    """상황마다 화재 경보가 한 번이라도 울린 회차 수를 센다."""
    counts = data[alarm].groupby("situation")["run_id"].nunique()
    return counts.reindex(data["situation"].unique(), fill_value=0)


def detection_delays(data, alarm):
    """화재 회차마다 자극 시작부터 첫 경보까지 걸린 초를 구한다. 놓치면 NaN이다."""
    # 자극 구간에만 "fire" 라벨이 있으므로, 불이 난 구역에서 불이 난 동안만 본다.
    fire = data["label"] == "fire"
    fire_start = data[fire].groupby("run_id")["ts"].min()
    first_alarm = data[fire & alarm].groupby("run_id")["ts"].min()
    return first_alarm.reindex(fire_start.index) - fire_start


def evaluate(data, alarm):
    """경보 하나의 성적을 정리한다."""
    counts = count_alarm_runs(data, alarm)
    delays = detection_delays(data, alarm)
    return {
        "오경보 회차": counts[FALSE_ALARMS].sum(),
        "가스 누출에서 울림": counts["gas_leak"],
        "놓친 화재": delays.isna().sum(),
        "평균 지연(초)": delays.mean(),
        "최대 지연(초)": delays.max(),
    }


def main():
    pd.set_option("display.unicode.east_asian_width", True)  # 한글 표의 줄을 맞춘다
    data = load_runs()

    results = {}
    counts = {}
    for name, (thresholds, min_sensors) in RULES.items():
        alarm = fire_alarm(data, thresholds, min_sensors)
        results[name] = evaluate(data, alarm)
        counts[name] = count_alarm_runs(data, alarm)

    print("규칙별 성적 (오경보 상황 80회차, 가스 누출 20회차, 화재 20회차)")
    print(pd.DataFrame(results).T.round(1).to_string())
    print("\n상황별로 화재 경보가 울린 회차 수 (상황마다 20회차)")
    print(pd.DataFrame(counts).T.to_string())

    # 기준을 높이거나 낮추면 오경보와 감지 지연이 어떻게 달라지는지 본다.
    for name in ["하나라도", "두 개 이상"]:
        sweep = {}
        for scale in [0.5, 1, 1.5, 2, 2.5]:
            scaled = {sensor: value * scale for sensor, value in THRESHOLDS.items()}
            scaled["flame"] = 1  # 불꽃은 0 또는 1이라 기준을 바꾸지 않는다
            alarm = fire_alarm(data, scaled, RULES[name][1])
            sweep[f"기준 x{scale}"] = evaluate(data, alarm)
        print(f"\n'{name}' 규칙의 기준을 바꿨을 때")
        print(pd.DataFrame(sweep).T.round(1).to_string())


if __name__ == "__main__":
    main()
