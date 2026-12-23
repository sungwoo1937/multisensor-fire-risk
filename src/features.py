"""최근 30초(윈도우)의 센서값을 모델이 볼 숫자(특징)로 요약한다.

값은 모두 노드의 기준선에서 오른 양으로 바꾼 뒤에 계산한다.
노드마다 평소 값이 다른 것이 모델에 영향을 주지 않게 하기 위해서다.
"""

import numpy as np
import pandas as pd

from baseline import CALIBRATION_S, rise_from_baseline
from dataset import load_runs

WINDOW_S = 30  # 윈도우 길이(초)
MIN_ROWS = 10  # 통신이 끊겨 윈도우에 값이 이보다 적으면 판단하지 않는다
SENSORS = ["temp", "hum", "smoke_raw", "gas_raw"]

# 1초에 이보다 많이 오르면 "오르는 중"으로 본다. 평소의 노이즈나 드리프트로는 넘지 않는 값이다.
RISING_SLOPE = {"temp": 0.02, "smoke_raw": 1, "gas_raw": 1}

# 분류 모델은 연기와 가스를 기준선보다 이만큼 낮은 값까지만 본다. 더 낮은 값은 위험 신호가 아니라 센서 고장이다.
# 그대로 두면 고장 난 센서가 제자리로 돌아올 때 가스가 늘어나는 것으로 착각한다.
LOWEST_RISE = {"temp": -np.inf, "hum": -np.inf, "smoke_raw": -50, "gas_raw": -50}

FEATURES = [f"{name}_{kind}" for name in SENSORS for kind in ["mean", "max", "slope", "std"]]
FEATURES += ["flame_max", "rising_count"]


def window_features(ts, rise, flame, cut_low=True):
    """윈도우 하나의 특징을 구한다.

    ts는 시각, rise는 센서별로 오른 양(행: 시각, 열: SENSORS), flame은 불꽃 값이다.
    cut_low가 True면 LOWEST_RISE보다 낮은 값을 자른다. 평소와 다른지 볼 때는 자르지 않아야 한다.
    """
    if cut_low:
        rise = np.maximum(rise, [LOWEST_RISE[name] for name in SENSORS])
    mean = rise.mean(axis=0)
    largest = rise.max(axis=0)
    std = rise.std(axis=0)

    # 기울기: 점들에 가장 잘 맞는 직선이 1초에 얼마나 오르는지. 값이 빠져 있어도 계산된다.
    t = ts - ts.mean()
    slope = t @ (rise - mean) / (t @ t)

    features = {}
    for i, name in enumerate(SENSORS):
        features[f"{name}_mean"] = mean[i]
        features[f"{name}_max"] = largest[i]
        features[f"{name}_slope"] = slope[i]
        features[f"{name}_std"] = std[i]
    features["flame_max"] = flame.max()
    # 온도, 연기, 가스 중 몇 개가 함께 오르는 중인지
    features["rising_count"] = sum(
        features[f"{name}_slope"] > limit for name, limit in RISING_SLOPE.items())
    return features


def make_windows(data, step=1, cut_low=True):
    """모든 회차와 노드에서 step초마다 윈도우를 하나씩 잘라 특징 표를 만든다.

    윈도우의 label은 마지막 1초의 상황이다. 즉 "지금 무슨 상황인가"를 맞히는 문제가 된다.
    recovery는 사건이 끝난 뒤의 회복 구간인지를 나타낸다.
    """
    data = data.reset_index(drop=True)
    rise = rise_from_baseline(data, SENSORS)
    run_start = data.groupby("run_id")["ts"].transform("min")

    rows = []
    for (run_id, node), group in data.groupby(["run_id", "node"]):
        ts = group["ts"].to_numpy()
        t = ts - run_start[group.index[0]]  # 회차가 시작된 뒤 지난 시간
        values = rise.loc[group.index].to_numpy()
        flame = group["flame"].to_numpy()
        label = group["label"].to_numpy()

        event = label != "normal"
        event_end = t[event].max() if event.any() else np.inf

        for end in range(len(t)):
            if t[end] < CALIBRATION_S or t[end] % step != 0:
                continue
            # 마지막 시각에서 30초 안에 있는 행만 고른다. 미래의 값은 쓰지 않는다.
            begin = np.searchsorted(t, t[end] - WINDOW_S, side="right")
            window = slice(begin, end + 1)
            if end + 1 - begin < MIN_ROWS:
                continue
            row = {"run_id": run_id, "node": node, "zone": node[0],
                   "ts": ts[end], "label": label[end],
                   "recovery": t[end] > event_end}
            row.update(window_features(t[window], values[window], flame[window], cut_low))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.unicode.east_asian_width", True)
    windows = make_windows(load_runs(), step=5)

    print(f"윈도우 {len(windows)}개, 특징 {len(FEATURES)}개")
    print(f"회복 구간 윈도우 {windows['recovery'].sum()}개는 학습할 때 뺀다.")

    used = windows[~windows["recovery"]]
    print("\n라벨별 윈도우 수와 특징의 평균")
    columns = ["temp_slope", "smoke_raw_mean", "smoke_raw_slope", "gas_raw_mean",
               "gas_raw_slope", "hum_mean", "rising_count"]
    table = used.groupby("label")[columns].mean().round(2)
    table.insert(0, "windows", used["label"].value_counts())
    print(table.to_string())


if __name__ == "__main__":
    main()
