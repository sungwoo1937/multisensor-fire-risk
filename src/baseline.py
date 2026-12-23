"""임계값 규칙으로 화재 경보를 울린다.

노드마다 평소 값(기준선)을 먼저 구하고, 거기서 얼마나 올랐는지를 본다.
AI와 비교할 기준이자, AI가 멈췄을 때 경보를 대신할 안전망이다.
"""

from collections import deque

import numpy as np
import pandas as pd

CALIBRATION_S = 60  # 회차가 시작된 뒤 이 시간 동안의 평균을 기준선으로 쓴다

# 기준선보다 이만큼 오르면 "기준을 넘었다"고 본다.
# 화재 회차의 가장 작은 상승폭(온도 10.5, 연기 1096, 가스 569)의 절반쯤으로 정했다.
# 불꽃은 0에서 1이 되면 기준을 넘은 것이다.
THRESHOLDS = {"temp": 5, "smoke_raw": 500, "gas_raw": 300, "flame": 1}

# 가스 누출 규칙: 가스가 기준 이상이면서 30초 전의 80%보다 줄지 않은 상태가 45초 이어지면 경보.
# 알코올은 금방 날아가서 30초 만에 약 61%로 줄어들기 때문에 45초를 채우지 못한다.
GAS_LOOKBACK_S = 30
GAS_KEEP = 0.8
GAS_HOLD_S = 45

# 범위 규칙: 30초 평균이 기준선에서 이보다 많이 변한 상태가 15초 이어지면 "평소와 다름"으로 본다.
# 평소 회차에서 본 가장 큰 변화의 약 1.15배다(docs/experiments.md의 Phase 5). 경보가 아니라 확인하라는 표시에만 쓴다.
USUAL_CHANGE = {"temp": 1.3, "hum": 4.2, "smoke_raw": 46, "gas_raw": 50}
RANGE_WINDOW_S = 30
RANGE_HOLD_S = 15

RESTART_S = 30  # 시각이 이보다 많이 뒤로 가면 센서가 다시 시작된 것으로 본다
MIN_CALIBRATION_ROWS = 10  # 기준선을 재는 데 필요한 최소 값의 수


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


class LiveRule:
    """노드 하나의 값을 하나씩 받아, 기준선을 재고 규칙 경보를 판단한다.

    fire: 센서 두 개 이상이 기준을 넘음. gas: 가스가 많은 채로 줄지 않고 이어짐.
    """

    COLUMNS = ["temp", "hum", "smoke_raw", "gas_raw", "flame"]

    def __init__(self):
        self.reset()

    def reset(self):
        """기준선부터 다시 잰다."""
        self.first_ts = None
        self.t = -1  # 첫 메시지 뒤로 지난 시간
        self.calibration = []  # 기준선을 재는 동안 모은 값
        self.baseline = None
        self.gas_history = deque()  # 최근 30초의 (시각, 가스 값)
        self.last_gas_off = None  # 가스 조건을 마지막으로 만족하지 않은 시각

    def update(self, message):
        """{"fire": True/False, "gas": True/False}를 돌려준다. 기준선을 재는 중이거나 버린 메시지면 None이다."""
        values = np.array([message[name] for name in self.COLUMNS], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("센서값이 숫자가 아님")
        if self.first_ts is None:
            self.first_ts = message["ts"]
        t = round(message["ts"] - self.first_ts, 3)

        if t < self.t - RESTART_S:  # 센서가 다시 시작됐다
            self.reset()
            return self.update(message)
        if t <= self.t:  # 늦게 도착했거나 중복된 메시지는 버린다
            return None
        self.t = t
        self.gas_history.append((t, message["gas_raw"]))

        if t < CALIBRATION_S:
            self.calibration.append(values)
            return None
        if self.baseline is None:
            if len(self.calibration) < MIN_CALIBRATION_ROWS:  # 값이 너무 적으면 기준선을 믿을 수 없다
                self.reset()
                return self.update(message)
            self.baseline = np.mean(self.calibration, axis=0)

        rise = dict(zip(self.COLUMNS, values - self.baseline))
        fire = sum(rise[name] >= limit for name, limit in THRESHOLDS.items()) >= 2
        return {"fire": bool(fire), "gas": self.judge_gas(t, rise["gas_raw"])}

    def judge_gas(self, t, gas_rise):
        """가스가 많은 채로 줄지 않는 상태가 GAS_HOLD_S초 이어졌는지 판단한다."""
        # 맨 앞에 30초 전(값이 빠졌다면 그 직전)의 값이 오도록 오래된 값을 버린다.
        while len(self.gas_history) > 1 and self.gas_history[1][0] <= t - GAS_LOOKBACK_S:
            self.gas_history.popleft()
        past_rise = self.gas_history[0][1] - self.baseline[self.COLUMNS.index("gas_raw")]

        staying = gas_rise >= THRESHOLDS["gas_raw"] and gas_rise >= GAS_KEEP * past_rise
        if not staying or self.last_gas_off is None:
            self.last_gas_off = t
        return bool(t - self.last_gas_off >= GAS_HOLD_S)


class RangeWatch:
    """노드 하나의 값이 평소 범위를 벗어난 채로 이어지는지 지켜본다."""

    def __init__(self):
        self.recent = deque()  # 최근 30초의 (시각, 값)
        self.last_usual = None  # 모든 센서가 마지막으로 평소 범위에 있던 시각

    def update(self, t, message, baseline):
        """평소와 다른 센서와 방향을 돌려준다. 예: {"gas_raw": "low"}. 평소와 같으면 빈 사전이다."""
        self.recent.append((t, [message[name] for name in USUAL_CHANGE]))
        while self.recent[0][0] <= t - RANGE_WINDOW_S:
            self.recent.popleft()
        if baseline is None:  # 기준선을 재는 중
            return {}

        mean = np.mean([values for _, values in self.recent], axis=0)
        usual_mean = [baseline[LiveRule.COLUMNS.index(name)] for name in USUAL_CHANGE]
        change = dict(zip(USUAL_CHANGE, mean - usual_mean))
        unusual = {name: "high" if change[name] > 0 else "low"
                   for name, limit in USUAL_CHANGE.items() if abs(change[name]) > limit}

        if self.last_usual is None:
            self.last_usual = t - 1
        if not unusual:
            self.last_usual = t
        return unusual if t - self.last_usual >= RANGE_HOLD_S else {}
