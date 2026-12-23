"""임계값 규칙으로 화재 경보를 울린다.

노드마다 평소 값(기준선)을 먼저 구하고, 거기서 얼마나 올랐는지를 본다.
AI와 비교할 기준이자, AI가 멈췄을 때 경보를 대신할 안전망이다.
"""

import pandas as pd

CALIBRATION_S = 60  # 회차가 시작된 뒤 이 시간 동안의 평균을 기준선으로 쓴다

# 기준선보다 이만큼 오르면 "기준을 넘었다"고 본다.
# 화재 회차의 가장 작은 상승폭(온도 10.5, 연기 1096, 가스 569)의 절반쯤으로 정했다.
# 불꽃은 0에서 1이 되면 기준을 넘은 것이다.
THRESHOLDS = {"temp": 5, "smoke_raw": 500, "gas_raw": 300, "flame": 1}


def rise_from_baseline(data, sensors):
    """각 행의 센서값이 그 노드의 기준선보다 얼마나 올랐는지 구한다."""
    start = data.groupby("run_id")["ts"].transform("min")
    calibration = data[data["ts"] < start + CALIBRATION_S]
    baseline = calibration.groupby(["run_id", "node"])[sensors].mean()

    # 각 행에 자기 회차, 자기 노드의 기준선을 붙인다.
    keys = pd.MultiIndex.from_frame(data[["run_id", "node"]])
    return data[sensors] - baseline.loc[keys].to_numpy()


def fire_alarm(data, thresholds=THRESHOLDS, min_sensors=1):
    """행마다 화재 경보가 울리는지(True/False) 판단한다.

    기준을 넘은 센서가 min_sensors개 이상이면 경보를 울린다.
    """
    rise = rise_from_baseline(data, list(thresholds))
    over = rise >= pd.Series(thresholds)

    # 기준선을 재는 동안에는 판단하지 않는다.
    start = data.groupby("run_id")["ts"].transform("min")
    ready = data["ts"] >= start + CALIBRATION_S

    return (over.sum(axis=1) >= min_sensors) & ready
