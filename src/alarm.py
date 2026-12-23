"""AI의 답이 몇 초 이어질 때만 경보를 울려서, 잠깐 튀는 오경보를 줄인다.

직접 실행하면 몇 초가 좋은지 선택용 회차로 비교한다.
"""

import joblib
import pandas as pd

from baseline import THRESHOLDS, fire_alarm
from dataset import make_hard_runs
from evaluate import FALSE_ALARMS, count_alarm_runs, detection_delays
from features import FEATURES, make_windows
from train_varied import VARIED_MODEL_PATH

# 노이즈 5배의 선택용 회차에서, 평소에 한 번도 울리지 않고 오경보가 규칙보다 많지 않은 가장 짧은 시간
HOLD_S = 15

CHOOSE_SEED = 7000  # 학습용, 시험용 회차와 겹치지 않는 선택용 회차
CANDIDATES = [1, 3, 5, 10, 15, 20, 30]


def hold_alarm(windows, alarm, seconds):
    """alarm이 seconds초 동안 끊기지 않고 이어진 순간부터 True를 돌려준다.

    windows는 make_windows의 결과처럼 회차와 노드 안에서 시간순이어야 한다.
    """
    ts = windows["ts"]
    group = [windows["run_id"], windows["node"]]

    # 경보가 마지막으로 꺼져 있던 시각. 처음부터 켜져 있었다면 시작 1초 전에 꺼져 있던 것으로 본다.
    last_off = ts.where(~alarm).groupby(group).ffill()
    last_off = last_off.fillna(ts.groupby(group).transform("min") - 1)

    return alarm & (ts - last_off >= seconds)


def main():
    pd.set_option("display.unicode.east_asian_width", True)
    data = make_hard_runs(CHOOSE_SEED, noise_scale=5)
    rule_counts = count_alarm_runs(data, fire_alarm(data, THRESHOLDS, min_sensors=2))
    print(f"노이즈 5배, 선택용 회차. 규칙의 오경보: {rule_counts[FALSE_ALARMS].sum()}/40회차")

    windows = make_windows(data).merge(
        data[["run_id", "node", "ts", "situation"]], on=["run_id", "node", "ts"])
    model = joblib.load(VARIED_MODEL_PATH)
    is_fire = pd.Series(model.predict(windows[FEATURES]) == "fire")

    rows = {}
    for seconds in CANDIDATES:
        alarm = hold_alarm(windows, is_fire, seconds)
        counts = count_alarm_runs(windows, alarm)
        delays = detection_delays(windows, alarm)
        rows[f"{seconds}초"] = {
            "오경보 회차(/40)": counts[FALSE_ALARMS].sum(), "평소에 울림(/10)": counts["normal"],
            "놓친 화재(/10)": delays.isna().sum(), "평균 지연(초)": round(delays.mean(), 1)}
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
