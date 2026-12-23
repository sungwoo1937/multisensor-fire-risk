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

# 실시간 화재 규칙: 연기가 기준을 넘고 온도나 불꽃도 기준을 넘거나, 연기만으로도 아주 짙으면 경보.
# "아무 센서나 두 개"로 하면 가스 난로(온도 + 가스)에도 울린다. 햇빛이 불꽃 센서를 잠깐 속일 수 있어 3초를 기다린다.
HEAVY_SMOKE = 1200
FIRE_HOLD_S = 3

# 실시간 가스 누출 규칙: 가스가 기준 이상이면서 30초 전의 80%보다 줄지 않은 상태가 90초 이어지면 경보.
# 알코올은 90초를 채우지 못한다. 연기가 가스보다 더 늘었으면 가스 누출이 아니라 불이나 요리다.
GAS_LEVEL = 600
GAS_LOOKBACK_S = 30
GAS_KEEP = 0.8
GAS_HOLD_S = 90

# 평소에는 기준선을 천천히 고친다. 하루 동안의 온도 변화나 센서의 느린 변화를 사건으로 착각하지 않게 한다.
ADAPT_S = 1800

# 센서 고장: 값이 잴 수 있는 범위의 끝에 붙어 있거나, 같은 값이 이만큼(초) 이어짐. 정상인 센서는 늘 조금씩 흔들린다.
RAILS = (0, 4090)
STUCK_S = 60

# 범위 규칙: 30초 평균이 기준선에서 이보다 많이 변한 상태가 15초 이어지면 "평소와 다름"으로 본다.
# 평소 회차에서 본 가장 큰 변화의 약 1.15배다(docs/experiments.md의 Phase 5). 경보가 아니라 확인하라는 표시에만 쓴다.
USUAL_CHANGE = {"temp": 1.3, "hum": 4.2, "smoke_raw": 46, "gas_raw": 50}
RANGE_WINDOW_S = 30
RANGE_HOLD_S = 15

RESTART_S = 30  # 시각이 이보다 많이 뒤로 가면 센서가 다시 시작된 것으로 본다
MIN_CALIBRATION_ROWS = 10  # 기준선을 재는 데 필요한 최소 값의 수
# 저장해 둔 기준선이 있을 때, 새로 잰 연기와 가스가 이보다 많이 다르면 이미 연기나 가스가 찬 것으로 보고 저장한 값을 쓴다.
KEEP_SAVED = 250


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

    fire: 연기와 함께 온도나 불꽃이 기준을 넘음. gas: 가스가 많은 채로 줄지 않고 이어짐.
    """

    COLUMNS = ["temp", "hum", "smoke_raw", "gas_raw", "flame"]

    def __init__(self, saved=None):
        """saved는 전에 재 둔 기준선이다. 있으면 60초를 기다리지 않고 바로 판단한다."""
        self.saved = None if saved is None else np.array(saved, dtype=float)
        self.reset()

    def reset(self):
        """기준선부터 다시 잰다."""
        self.calibrated = False  # 켜진 뒤에 기준선을 새로 쟀는지
        self.first_ts = None
        self.t = -1  # 첫 메시지 뒤로 지난 시간
        self.calibration = []  # 기준선을 재는 동안 모은 값
        self.baseline = None
        self.gas_history = deque()  # 최근 30초의 (시각, 가스 값)
        self.last_gas_off = None  # 가스 조건을 마지막으로 만족하지 않은 시각
        self.last_fire_off = None  # 화재 조건을 마지막으로 만족하지 않은 시각

    def update(self, message):
        """{"fire": True/False, "gas": True/False}를 돌려준다. 기준선을 재는 중이거나 버린 메시지면 None이다."""
        values = np.array([message[name] for name in self.COLUMNS], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("센서값이 숫자가 아님")
        if self.first_ts is None:
            self.first_ts = message["ts"]
        t = round(message["ts"] - self.first_ts, 3)

        if t < self.t - RESTART_S:  # 센서가 다시 시작됐다. 불이 난 도중일 수 있으므로 재 둔 기준선은 기억한다
            if self.calibrated:
                self.saved = self.baseline
            self.reset()
            return self.update(message)
        if t <= self.t:  # 늦게 도착했거나 중복된 메시지는 버린다
            return None
        self.t = t
        self.gas_history.append((t, message["gas_raw"]))

        if t < CALIBRATION_S:
            self.calibration.append(values)
            if self.saved is None:
                return None
            self.baseline = self.saved.copy()
        elif not self.calibrated:
            if len(self.calibration) >= MIN_CALIBRATION_ROWS:
                self.baseline = self.choose_baseline(np.mean(self.calibration, axis=0))
            elif self.saved is None:  # 값이 너무 적으면 기준선을 믿을 수 없다
                self.reset()
                return self.update(message)
            else:
                self.baseline = self.saved.copy()
            self.calibrated = True

        rise = dict(zip(self.COLUMNS, values - self.baseline))
        if self.calibrated:
            self.adapt(values, message)
        return {"fire": self.judge_fire(t, rise), "gas": self.judge_gas(t, rise["gas_raw"], rise["smoke_raw"])}

    def choose_baseline(self, measured):
        """새로 잰 기준선을 쓰되, 연기나 가스가 저장한 값과 크게 다르면 그 센서는 저장한 값을 쓴다."""
        if self.saved is not None:
            for name in ("smoke_raw", "gas_raw"):
                i = self.COLUMNS.index(name)
                if abs(measured[i] - self.saved[i]) > KEEP_SAVED:
                    measured[i] = self.saved[i]
        return measured

    def adapt(self, values, message):
        """평소 범위 안에 있는 센서만 기준선을 지금 값 쪽으로 아주 조금 옮긴다."""
        for i, name in enumerate(self.COLUMNS[:-1]):
            if abs(values[i] - self.baseline[i]) <= USUAL_CHANGE[name]:
                self.baseline[i] += (values[i] - self.baseline[i]) / ADAPT_S

    def judge_fire(self, t, rise):
        """화재 조건이 FIRE_HOLD_S초 이어졌는지 판단한다."""
        smoke = rise["smoke_raw"]
        hot = rise["temp"] >= THRESHOLDS["temp"] or rise["flame"] >= THRESHOLDS["flame"]
        burning = (smoke >= THRESHOLDS["smoke_raw"] and hot) or smoke >= HEAVY_SMOKE
        if not burning or self.last_fire_off is None:
            self.last_fire_off = t
        return bool(t - self.last_fire_off >= FIRE_HOLD_S)

    def judge_gas(self, t, gas_rise, smoke_rise):
        """가스가 많은 채로 줄지 않는 상태가 GAS_HOLD_S초 이어졌는지 판단한다."""
        # 맨 앞에 30초 전(값이 빠졌다면 그 직전)의 값이 오도록 오래된 값을 버린다.
        while len(self.gas_history) > 1 and self.gas_history[1][0] <= t - GAS_LOOKBACK_S:
            self.gas_history.popleft()
        past_rise = self.gas_history[0][1] - self.baseline[self.COLUMNS.index("gas_raw")]

        broken = self.gas_history[-1][1] >= RAILS[1]
        staying = gas_rise >= GAS_LEVEL and gas_rise >= GAS_KEEP * past_rise and gas_rise > smoke_rise and not broken
        if not staying or self.last_gas_off is None:
            self.last_gas_off = t
        return bool(t - self.last_gas_off >= GAS_HOLD_S)


class RangeWatch:
    """노드 하나의 값이 평소 범위를 벗어난 채로 이어지는지 지켜본다."""

    def __init__(self):
        self.recent = deque()  # 최근 30초의 (시각, 값)
        self.changed = {}  # 센서 -> (값이 마지막으로 바뀐 시각, 그 값)
        self.last_usual = None  # 모든 센서가 마지막으로 평소 범위에 있던 시각

    def update(self, t, message, baseline):
        """평소와 다른 센서와 방향을 돌려준다. 예: {"gas_raw": "low"}. 평소와 같으면 빈 사전이다.

        방향은 high, low이고, 센서가 고장 난 것으로 보이면 fault다.
        """
        faults = self.find_faults(t, message)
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
        return {**(unusual if t - self.last_usual >= RANGE_HOLD_S else {}), **faults}

    def find_faults(self, t, message):
        """값이 끝에 붙어 있거나 멈춘 ADC 센서를 찾는다."""
        faults = {}
        for name in ("smoke_raw", "gas_raw"):
            value = message[name]
            if name not in self.changed or self.changed[name][1] != value:
                self.changed[name] = (t, value)
            at_rail = value <= RAILS[0] or value >= RAILS[1]
            if t - self.changed[name][0] >= STUCK_S or (at_rail and t - self.changed[name][0] >= RANGE_HOLD_S):
                faults[name] = "fault"
        if message.get("dht_lost_s", 0) >= STUCK_S:  # 온습도 센서를 계속 읽지 못한다
            faults["temp"] = "fault"
        return faults
